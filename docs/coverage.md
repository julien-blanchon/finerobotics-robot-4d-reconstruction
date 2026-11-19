# Coverage of the finerobotics families (2026-11-18)

Every family of the finerobotics Hugging Face org, with its kind, hours, robot or device and
r4r status. Hours are Hugging Face metadata (`meta/info.json`: `total_frames / fps`, summed
over a repo's roots, geometry twins left out; fetched with the Hub API, small meta files only,
2026-11-18; `experiments/status/hf_roots.csv`). Statuses of robot roots are those of
[`status.md`](status.md) (same records, same bar definitions); UMI statuses come from the
feasibility test below ([`priors/onboarding/umi.md`](../priors/onboarding/umi.md)). Built by
`experiments/status/coverage.py` (the table between the markers).

**Kinds.** *robot real*, *robot sim*: a robot with a description and joint states (or
recorded end-effector poses); *UMI / handheld gripper*: a hand-held gripper whose 6-DoF pose
is tracked (VIO, SLAM, Quest, motion capture) with a camera on it; *egocentric human*: people
filmed from a head- or body-worn camera, with or without hand poses and gloves: **no FK,
skipped**; *other*: robot videos without any state (RoVid-X), whole-body human capture
(gen-humanwholebody), multi-view capture rigs without a device.

**Name differences** between the list and the Hub (checked): axis = `axis-v1`, community-v3 =
`huggingface-community-v3`, droid = `droid-v3`, fineart = `FineART`, grail = `nvidia-grail`,
high-quality-folding = `huggingface-high-quality-folding`, robomind / robomind2 =
`robomind-v1` / `robomind-v2`, trex = `t-rex`, interndata-a1-real and -sim = one repo
`interndata-a1` (root `a2d` real, the rest sim), g1_wbt_dex1_building-children-table =
`G1_WBT_Dex1_Building-Children-Table`, gen-humanego = `gen-humanego` + `gen-humanego-part2`,
human-1m-100k = four repos (`human-1m-100k`, `-part2..4`) without any `meta/` (hours unknown).
In the delivery: fetchman-data = `fetchman`, full_folding = `full-folding`, g1_wbt… =
`g1-childrens-table`, lingyu-realworld-robotics = `lingyu`, robotwin_unified =
`robotwin-unified`, sharpadex-v1.0 = `sharpadex`. The `robocasa365-pretrain-{atomic,composite,mg}`
repos duplicate `robocasa365/datasets--*` (same frames) and are not counted again.

## Hours by kind and status

<!-- coverage:begin -->
| kind | passing | close | failing | unvalidated | blocked | not attempted | skipped (user decision) | skipped (egocentric) | skipped (no robot or device) | total |
|---|---|---|---|---|---|---|---|---|---|---|
| robot real | 18,870 | 1,734 | 1,038 | 1,802 | 42 | 75 | 2,350 | 0 | 0 | 25,911 |
| robot sim | 32,913 | 0 | 0 | 138 | 298 | 4.4 | 0 | 0 | 0 | 33,354 |
| UMI / handheld gripper | 14,581 | 0 | 0 | 4,372 | 0 | 545 | 4.8 | 0 | 0 | 19,503 |
| egocentric human | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 137,625 | 0 | 137,625 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8,437 | 8,437 |
| **all** | 66,364 | 1,734 | 1,038 | 6,312 | 340 | 625 | 2,355 | 137,625 | 8,437 | 224,830 |

Status hours are the record hours of `docs/status.md` for robot roots (they can differ slightly from the Hugging Face totals: geometry twins, variants, subsets); UMI and skipped hours are Hugging Face hours.

| family | Hugging Face repo | kind (h) | hours | robot or device | status (h) |
|---|---|---|---|---|---|
| egocentric-100k | egocentric-100k | egocentric human | 100,374 | — | skipped (egocentric) 100,374 |
| syngrasp-1b | syngrasp-1b | robot sim | 11,292 | franka__panda | passing 11,292 |
| hubego-100k | hubego-100k | egocentric human | 10,122 | — | skipped (egocentric) 10,122 |
| egosuite | egosuite | egocentric human | 9,602 | — | skipped (egocentric) 9,602 |
| realomni-10kh | realomni-10kh | UMI / handheld gripper | 9,011 | human_dual_hand_umi | passing 9,011 |
| rekadaily-10k | rekadaily-10k | egocentric human | 7,830 | — | skipped (egocentric) 7,830 |
| rovid-x | rovid-x | other | 5,947 | — | skipped (no robot or device) 5,947 |
| molmobot | molmobot | robot sim | 5,228 | franka__panda, rainbow__rby1 | passing 5,228 |
| airoa-moma-5k | airoa-moma-5k | robot real | 5,025 | toyota__hsr | passing 5,025 |
| openneodata | openneodata | UMI / handheld gripper 3,004; robot real 1,998 | 5,002 | arx__x5, flexiv__rizon4, trossen__aloha, umi, umi_single, ur__ur5e | passing 1,764; failing 157; unvalidated 3,081 |
| interndata-a1-sim | interndata-a1 | robot sim | 3,867 | agibot__g1, agilex__aloha_agilex, arx__x5, franka__panda | passing 3,867 |
| axis | axis-v1 | robot sim 3,263; egocentric human 106 | 3,369 | franka__panda, rethink__sawyer | passing 3,263; skipped (egocentric) 106 |
| agibot-world | agibot-world | robot real 3,340; robot sim 11 | 3,351 | agibot__g1, agibot__g2 | passing 3,142; close 198; unvalidated 11 |
| abc-130k | abc-130k | robot real | 2,498 | i2rt__yam | passing 2,475; unvalidated 23 |
| gen-humanwholebody | gen-humanwholebody | other | 2,490 | — | skipped (no robot or device) 2,490 |
| groot-x-embodiment-sim | groot-x-embodiment-sim | robot sim | 2,255 | fourier__gr1, franka__panda, galaxea__r1_pro, unitree__g1 | passing 2,242; unvalidated 13 |
| hy-embodied | hy-embodied | UMI / handheld gripper | 2,165 | hy_handheld_umi | passing 2,165 |
| hifi-umi-2k | hifi-umi-2k | UMI / handheld gripper | 2,137 | simpleai_umi_4.0 | passing 2,137 |
| robocasa365 | robocasa365 | robot sim | 2,019 | franka__panda | passing 2,019 |
| open-x-embodiment | open-x-embodiment | robot real 1,918; robot sim 66 | 1,983 | berkeley_gnm_cory_hall, berkeley_gnm_sac_son, clearpath__jackal, denso__cobotta, dlr__edan, dlr__sara, everyday-robots__mobile-manipulator, fanuc__lrmate200id7l, franka__panda, hello-robot__stretch, kinova__gen3, kinova__jaco2_7dof, kuka, kuka__iiwa7, rethink__sawyer, robo_net, trossen__aloha, trossen__aloha_mobile, ufactory__xarm6, ufactory__xarm7, unitree__a1, ur__ur5e, willow-garage__pr2 | skipped (user decision) 1,983 |
| 2026-challenge-demos | 2026-challenge-demos | robot sim | 1,953 | galaxea__r1_pro | passing 1,953 |
| gen-humanego | gen-humanego, gen-humanego-part2 | egocentric human | 1,848 | — | skipped (egocentric) 1,848 |
| fineart | FineART | robot real | 1,718 | trossen__ai_stationary | passing 1,718 |
| fetchman-data | fetchman-data | robot sim | 1,445 | unitree__g1 | passing 1,445 |
| robocoin | robocoin | robot real | 1,295 | agibot__g1, agilex__cobot_magic, ai2robotics__alphabot-2, discover-robotics__airbot-mmk2, galaxea__r1_lite, galbot__g1, leju__kuavo-4, realman__rmc-aida-l, trossen__aloha, unitree__g1, unitree__g1-inspire | passing 469; close 169; failing 238; unvalidated 409; blocked 10 |
| tracker-pov | tracker-pov | egocentric human | 1,197 | — | skipped (egocentric) 1,197 |
| iumi | iumi | UMI / handheld gripper | 1,169 | umi_bimanual_gripper | passing 1,169 |
| egoverse | egoverse | egocentric human | 1,147 | — | skipped (egocentric) 1,147 |
| daimon-infinity | daimon-infinity | UMI / handheld gripper 1,083; egocentric human 42 | 1,124 | daimon_dual_ugripper, daimon_ugripper_left, daimon_ugripper_right | unvalidated 1,083; skipped (egocentric) 42 |
| robomind2 | robomind-v2 | robot real 1,050; robot sim 23 | 1,072 | agilex__cobot_magic, agilex__cobot_magic_mobile, arx__x5, franka__panda, ur__ur5e, x-humanoid__tianyi2, x-humanoid__tien-kung | passing 570; failing 147; unvalidated 309; blocked 23; not attempted 23 |
| xperience-10m | xperience-10m | egocentric human | 1,057 | — | skipped (egocentric) 1,057 |
| interndata-m1 | interndata-m1 | robot sim | 1,038 | agilex__aloha_agilex, franka__panda | passing 874; blocked 164 |
| openaoe-2000h | openaoe-2000h | egocentric human | 962 | — | skipped (egocentric) 962 |
| dreamzero-egoverse-360-pretrain | dreamzero-egoverse-360-pretrain | egocentric human | 834 | — | skipped (egocentric) 834 |
| egodex | egodex | egocentric human | 829 | — | skipped (egocentric) 829 |
| primebot-challenge | primebot-challenge | robot real 532; UMI / handheld gripper 201 | 733 | umi, umi_bimanual_gripper, umi_gripper, x2w | passing 532 + umi-bimanual-gripper 100 (own episodes); umi-gripper blocked 4.8; umi not attempted 96 |
| molmoact2-yam | molmoact2-yam | robot real | 704 | i2rt__yam | passing 704 |
| nvidia-kitchen-demos | nvidia-kitchen-demos | robot sim | 612 | franka__panda | passing 612 |
| stereo-550 | stereo-550 | egocentric human | 549 | — | skipped (egocentric) 549 |
| robobrain-x0 | robobrain-x0 | robot real | 520 | robobrain_native_RoboBrain_Robotic_AGXCompany2, robobrain_native_RoboBrain_Robotic_Agilex_2nd, robobrain_native_Robotic_r1lite | passing 175; failing 345 |
| droid | droid-v3 | robot real | 512 | franka__panda | passing 512 |
| robointer-droid | robointer-droid | robot real | 512 | franka__panda | passing 512 |
| rw-rl | rw-rl | robot real | 503 | agibot__g2, agilex__piper, galaxea__r1_lite, thefrenchhandle__so101 | passing 166; failing 49; unvalidated 288 |
| galaxea-open-world | galaxea-open-world | robot real | 484 | galaxea__r1_lite | passing 484 |
| wiyh | wiyh | egocentric human | 462 | — | skipped (egocentric) 462 |
| fastumi-100k | fastumi-100k | UMI / handheld gripper | 448 | fastumi_dual_arm, fastumi_single_arm | unvalidated 186; not attempted 262 |
| hiw-500 | hiw-500 | robot real | 378 | unitree__g1 | close 378 |
| community-v3 | huggingface-community-v3 | robot real | 367 | agilex__aloha_agilex, agilex__piper, arx__x5, franka__panda, hello-robot__stretch, hello-robot__stretch3, koch, mcx, moss, mycobot320, realman__rm65, robotis__ffw, rx200, sam, sam_two, thefrenchhandle__so101, therobotstudio__so100, trossen__ai_stationary, trossen__aloha, trossen__aloha_mobile, trossen__viperx_300, trossen__widowx_250, ufactory__lite6, ufactory__xarm6, ufactory__xarm7, unitree__g1, unitree__g1-inspire, unitree__z1, unknown, ur__ur5e | skipped (user decision) 367 |
| realsource-world | realsource-world | robot real | 341 | realman__rmc-aida-l | passing 341 |
| sharpadex-v1.0 | sharpadex-v1.0 | robot real | 300 | SharpaDex bimanual dexterous | passing 300 |
| robomind | robomind-v1 | robot real 224; robot sim 55 | 279 | agilex__cobot_magic, franka__fr3, franka__panda, ur__ur5e, x-humanoid__tien-kung | passing 94; unvalidated 146; blocked 3.5; not attempted 35 |
| captaincook4d | captaincook4d | egocentric human | 267 | — | skipped (egocentric) 267 |
| kai0 | kai0 | robot real | 213 | agilex__cobot_magic | passing 97; close 115 |
| stera-10m | stera-10m | egocentric human | 181 | — | skipped (egocentric) 181 |
| habit | habit | robot real | 164 | franka__fr3 | unvalidated 164 |
| actionnet | actionnet | robot real | 156 | fourier__gr1t1 | passing 156 |
| lingyu-realworld-robotics | lingyu-realworld-robotics | robot real | 139 | TeleAvatar | close 139 |
| full_folding | full_folding | robot real | 131 | enactic__openarm | close 131 |
| dreamdojo-gr1 | dreamdojo-gr1 | robot real | 105 | fourier__gr1 | passing 88; unvalidated 17 |
| bridgedata2 | bridgedata2 | robot real | 100 | trossen__widowx_250 | failing 50; unvalidated 50 |
| touchscale | touchscale | egocentric human | 100 | — | skipped (egocentric) 100 |
| diverseumi-sample100 | diverseumi-sample100 | UMI / handheld gripper | 100 | bimanual_handheld_umi | unvalidated 100 |
| soft-yubi-100h | soft-yubi-100h | UMI / handheld gripper | 99 | — | passing 99 |
| let-base | let-base | robot sim 58; robot real 31 | 88 | leju__kuavo-4 | unvalidated 35; blocked 54 |
| rw-rl-hil | rw-rl-hil | robot real | 82 | galaxea__r1_lite | unvalidated 82 |
| xrobotwin | xrobotwin | robot sim | 79 | abb__yumi, agilex__aloha_agilex, agilex__piper, arx__x5, fanuc__m710ic, flexiv__rizon4, flexiv__rizon4s, franka__fr3, franka__panda, kinova__gen3, kinova__jaco2_7dof, rethink__sawyer, trossen__viperx_300, ufactory__xarm6, ufactory__xarm7, ur__ur10e, ur__ur5e | unvalidated 55; blocked 19; not attempted 4.4 |
| grail | nvidia-grail | robot sim | 62 | unitree__g1 | blocked 62 |
| holoassist | holoassist | egocentric human | 58 | — | skipped (egocentric) 58 |
| g1_wbt_dex1_building-children-table | G1_WBT_Dex1_Building-Children-Table | robot real | 58 | unitree__g1 | unvalidated 58 |
| robotwin_unified | robotwin_unified | robot sim | 56 | agilex__aloha_agilex | passing 56 |
| handson | handson | robot sim | 56 | rokae__ar5-wuji1-bimanual | passing 56 |
| humangen | humangen | egocentric human | 56 | — | skipped (egocentric) 56 |
| vista-umi-5k | vista-umi-5k | UMI / handheld gripper | 54 | fastumi_pro_bimanual_handheld | not attempted 54 |
| trex | t-rex | robot real | 51 | dexmate__vega-1 | passing 51 |
| aist-bimanip | aist-bimanip | robot real | 50 | trossen__aloha | unvalidated 50 |
| deco50 | deco50 | robot real | 50 | unitree__h1_2 | close 45; failing 4.7 |
| dexmimicgen | dexmimicgen | robot sim | 40 | fourier__gr1, franka__panda | passing 5.8; unvalidated 35 |
| humanoid-everyday | humanoid-everyday | robot real | 32 | unitree__g1, unitree__h1_2 | close 15; failing 16 |
| molmoact | molmoact | robot real | 31 | franka__panda | unvalidated 31 |
| high-quality-folding | huggingface-high-quality-folding | robot real | 30 | enactic__openarm | unvalidated 30 |
| rdt-ft-data | rdt-ft-data | robot real | 30 | agilex__cobot_magic | failing 30 |
| data-scaling-laws | data-scaling-laws | UMI / handheld gripper | 29 | umi_native_observations | not attempted 29 |
| xvla-soft-fold | xvla-soft-fold | robot real | 26 | agilex__aloha_agilex | passing 26 |
| armnetbench | armnetbench | robot real | 26 | thefrenchhandle__so101 | unvalidated 26 |
| biplay | biplay | robot real | 21 | trossen__aloha | unvalidated 21 |
| hrdexdb | hrdexdb | robot real 17; egocentric human 1.7 | 19 | ufactory__xarm6-allegro-v5, ufactory__xarm6-inspire-rh56dftp, ufactory__xarm6-inspire-rh56f1 | not attempted 17; skipped (egocentric) 1.7 |
| petaldex | petaldex | robot real | 11 | tianji__marvin-wuji-hand | close 11 |
| interndata-a1-real | interndata-a1 | robot real | 8.5 | agibot__g1 | unvalidated 8.5 |
| vitra-teledata | vitra-teledata | robot real | 5.7 | realman__rm75-xhand | blocked 5.7 |
| deform360 | deform360 | UMI / handheld gripper 4.8; other 0.3 | 5.1 | deform360_bimanual_gripper, deform360_capture, deform360_gripper | skipped (user decision) 4.8; skipped (no robot or device) 0.3 |
| human-1m-100k | human-1m-100k, human-1m-100k-part2, human-1m-100k-part3, human-1m-100k-part4 | egocentric human | unknown (no meta) | — | skipped (egocentric) 0 |
<!-- coverage:end -->

The table lists, per family, its kinds with their hours, the robot or device, and the hours by
status. Robot families missing from the delivery under their Hugging Face name: only
`2026-challenge-demos` (now onboarded). Egocentric families (137,625 h) get no FK and are
skipped; `human-1m-100k` has no `meta/` on the Hub (hours unknown).

## Skipped robot datasets (not attempted or only touched)

Robot roots whose status is `not attempted` (no priors) or `unvalidated` (priors written, no
held-out click set or ground-truth check), from `experiments/status/build.py` over the
2026-11-18 inventory, plus Hugging Face roots absent from the delivery. Grouped by family and
embodiment, ranked by hours (Hugging Face `meta/info.json`). 445 roots, 2,952 h in the
delivery; 2026-challenge-demos adds 1,953 h. Blocked robot roots (a reason on record:
robonet 690 h, interndata-m1 agilex-dual-arm 164 h, bc-z 152 h, …) are not repeated here.

**Not in the delivery under its HF name:**
- `2026-challenge-demos` (BEHAVIOR-1K 2026, Galaxea R1 Pro sim, 1,953 h, 20,000 episodes, 100
  tasks): onboarded in this pass, see below.
- `agibot-world/g2a-simulation` (11.3 h) and `interndata-a1/a2d` (8.5 h, delivered as
  `interndata-a1-real/a2d`) are in the delivery; they are listed below.
- `robocasa365-pretrain-{atomic,composite,mg}` duplicate `robocasa365/datasets--*` (same
  episode and frame counts: 7,356 / 24,687 / 536,030 episodes); nothing to onboard.

| # | family / root group | robot | h | roots | description | cameras | recorded | on record | next step |
|---|---|---|---|---|---|---|---|---|---|
| 1 | open-x-embodiment/kuka | KUKA iiwa (QT-Opt bin) | 238 | 1 | built (no `robot.json`; IK side table) | 1 static (`image`) | EE pose only, joints by `r4r ik` | joints by IK; camera not calibrated | place the static camera by clicks on a few sessions; the camera moves between sessions, so check how many setups |
| 2 | robocoin galbot__g1 (lane102, 105, 04, 22, 108, …) | Galbot G1 (wheeled, 2 arms) | 196 | 6 | delivered `galbot_one_golf_fixed_base.urdf` | head + 2 wrists | joints (body, head, arms); base pose not recorded (4 wheel speeds only) | lane102 rig 2.52 px on 3 episodes with by-eye mounts; lane04 a second variant | held-out fresh clicks on lane102; standing episodes only until the base is driven from the wheels |
| 3 | community-v3 so100 (119 roots) | TheRobotStudio SO-100 | 181 | 119 | delivered `so100.urdf` | 1-3 static, some wrist | joints | joint convention verified; static cameras placed per root by eye | many re-placed static cameras: `r4r picks` (transferred points) on the largest roots, clicks on a sample |
| 4 | rw-rl so101 (5 MINT-SJTU roots) | SO-101 bimanual | 176 | 5 | delivered `so101_bimanual.urdf` | 2 wrists + front | joints | priors by transfer from insert-spray (same rig) | fresh clicks on 2 roots (wrists and right_front); write if under 20 px |
| 5 | habit | Franka FR3 bimanual | 164 | 1 | corrected rig URDF in priors | exo, front, 2 wrists, human_front (worn) | joints | rest and far-reach poses aligned (jaw-line clicks) | fresh checked held-out clicks; human_front stays uncalibrated |
| 6 | open-x-embodiment Franka roots (furniture-bench 110 h, cmu-play-fusion 13, utaustin-mutex 5, austin-sirius 4, nyu-franka-play 2.5, …) | Franka Panda | 142 | 9 | delivered `panda.urdf` | 1 static + wrist | joints (furniture-bench also EE) | furniture-bench draft priors; the others not attempted | furniture-bench: static camera by clicks, wrist mount by `r4r fit`; the small roots after it |
| 7 | robocoin alphabot-2 (lane101, lane12) | AI2Robotics AlphaBot 2 | 135 | 2 | delivered `ai2_bot2.urdf` | head, chest, 2 wrists | joints; neck/torso partly unrecorded | lane101 rig 2.91 px, 96 % inliers on 3 episodes | fresh clicks on lane101 |
| 8 | robomind2 agilex-mobile-9b0e1fbfc5ad | AgileX Cobot Magic mobile | 103 | 1 | delivered `cobot_magic_mobile.urdf` | front + 2 wrists | joints, base pose (quaternion heading) | base drives within episodes | odometry `pose` from the quaternion heading, then rig + clicks |
| 9 | robocoin galaxea r1-lite (lane03, 107, 23, 16) | Galaxea R1 Lite | 101 | 4 | delivered `urdf_r1lite_2025.urdf` | head + 2 wrists | arm joints; no torso or chassis state | cameras right, base frame off by the unrecorded torso | per-episode torso as a free body (light route), as galaxea-open-world |
| 10 | rw-rl agibot__g2 (7 roots) | AgiBot G2 | 101 | 7 | delivered `G2_omnipicker_fixed_dual.urdf` (corrected `agibot__g2` exists) | 6 (fisheyes, stereo, top) | joints | g2-box-unpack-pack rigged, others ready by transfer | fresh clicks on 2 roots; same priors as g2-cohort-01 |
| 11 | robomind tien-kung (6 roots) + robomind2 tienkung-humanoid-01fd (59 h) | X-Humanoid Tien Kung | 157 | 7 | delivered `humanoid.urdf` | 1 static (`camera_top`) | joints | single static camera, placed by eye | clicks per setup (`rig --picks`); no other camera to anchor it |
| 12 | robomind2 dual-franka (d268610d68b8 70 h; dual-franka-sim-a7e895337643 23 h, not attempted) | Franka Panda bimanual | 93 | 2 | delivered rig URDFs | 4 static (+2 wrists on sim) | joints; sim also `eef_pose` | d268: one setup placed by clicks | sim (tried 2026-11-18): Panda hands, two facing arms, 4 static + 2 wrist cameras, no recorded cameras. A rig from bare priors (episodes 100 3000 6000 9000, stride 2) found no PnP start for the static cameras and ended without a solution. Place the statics by eye (`r4r preview`) or by picks first, then rig; check EE against `eef_pose` (14 = 2 × xyz + quaternion, as the real root's `ee_record`). d268: per-setup clicks |
| 13 | community-v3 so101 (107 roots) | SO-101 | 88 | 107 | delivered `so101_bimanual.urdf` | static + some wrist | joints | convention verified; static cameras per root | as so100 |
| 14 | rw-rl-hil r1-lite (9 roots) | Galaxea R1 Lite | 82 | 9 | delivered `urdf_r1lite_2025.urdf` | head + 2 fisheye wrists | arm joints, no torso state | hang-clothes: fisheye wrists fitted | priors from rw-rl r1lite (passing at 14.8 px); fresh clicks |
| 15 | robomind franka (top-1280x720 17 h, 1rgb 8.7, top-640 8.3 not attempted; 5 sim roots 47 h unvalidated) | Franka Panda | 81 | 11 | delivered `panda.urdf` | top + left/right (real); handeye + externals (sim) | joints; real also `end_pose` (6) | sim roots: no record; real: not attempted | real top: clicks on a few setups (check how often the top camera moves); sim: rig + GT if the sim records cameras |
| 16 | openneodata arx5-single | ARX X5 single arm | 77 | 1 | delivered `X5A.urdf` | wrist + third_view | joints | wrist and EE held on every episode; third view NaN outside setups | stations + `r4r station` as arx5 (bimanual, passing) |
| 17 | robocoin cobot-magic (lane05, 07, 08, 14, …) | AgileX Cobot Magic | 71 | 5 | delivered `cobot_magic.urdf` | low front + 2 wrists | joints | lane05 front camera re-placed per repo | wrists by transfer from robomind agilex-real; fronts per repo by picks |
| 18 | g1-childrens-table | Unitree G1 + Dex1 | 58 | 1 | from hiw-500 (no `robot.json`) | head stereo + IR | joints (from the hiw-500 mapping) | head eyes from the hiw-500 refit | fresh clicks on the head view |
| 19 | aist-bimanip (schema-01..04) | Trossen ALOHA | 50 | 4 | delivered `aloha.urdf` | high, low, 2 wrists, 2 depth | joints | cam_high and wrists right on 6 episodes | cam_low placement; fresh clicks |
| 20 | bridgedata2 rgb3/rgb4 | WidowX 250 | 50 | 2 | delivered `widowx_250.urdf` | 3 static | EE pose only (joints by IK) | joints by IK | static cameras re-placed per session: picks per session |
| 21 | robomind2 ark-mobile-91a8 | ARX X5 mobile (ARK) | 40 | 1 | rig URDF | top + 2 wrists | joints | wrist mounts refit from fingertips | fresh clicks |
| 22 | robocoin airbot-mmk2 (3 roots) | Discover Robotics AIRBOT MMK2 | 37 | 3 | delivered `airbot_mmk2.urdf` | head, front, 2 wrists | arm joints; head pitch and lift unrecorded | by-eye priors | free head pitch / lift per episode (light route) |
| 23 | let-base kuavo (sim-rq2f85, real-dex-hand-code-depth) | Leju Kuavo 4 | 35 | 2 | delivered `biped_s45.urdf` | head + 2 wrists | joints incl. legs | standing episodes usable; 60 % walk | standing-only validation; walking needs leg odometry |
| 24 | robomind2 dual-ur5 (cbcb 32 h) + robomind ur5e roots | UR5e bimanual | 33 | 2 | corrected rig URDF in priors | 4 static + 2 wrists | joints | corrected rig description | rig + fresh clicks |
| 25 | molmoact | Franka Panda | 31 | 1 | delivered `panda.urdf` | 2 static + wrist | EE pose (joints by IK) | joints by IK | clicks for the 2 static cameras |
| 26 | high-quality-folding | Enactic OpenArm | 30 | 1 | delivered `openarm_v20_bimanual.urdf` | base + 2 wrists | joints | base camera by eye; wrist mounts unplaced | wrist mounts from full-folding (close) |
| 27 | robocoin unitree g1 (6 roots) + g1-inspire | Unitree G1 | 36 | 7 | delivered `g1_29dof*.urdf` | head + wrists | joints | as lane110 | fresh clicks on the largest root |
| 28 | robocoin lane06 agibot-g1 | AgiBot G1 | 27 | 1 | delivered `G1_omnipicker.urdf` | 8 | joints; lift inferred | priors by transfer from g1-cohort-04 | fresh clicks |
| 29 | armnetbench so101 | SO-101 | 26 | 2 | rig URDF in priors | top + 2 wrists | joints | wrists do not see the jaws; mount search failed | top camera by picks; wrists from the standard SO-101 mount |
| 30 | abc-130k/abc-1280x720 | i2rt YAM | 23 | 1 | delivered `yam_bimanual.urdf` | top + 2 wrists | joints | ready: stations 0 and 1 solved | fresh clicks (as abc-640/848, passing) |
| 31 | community-v3 xarm6, arx5, aloha, koch, piper, … (≈60 roots) | various | ≈70 | ≈60 | delivered per root | mostly static | joints | partly not attempted | after the large roots; picks per root |
| 32 | dexmimicgen (8 roots) | Panda bimanual, GR1 (sim) | 35 | 8 | delivered rig URDFs | agentview + wrists | joints | cameras from source, not run | GT check against the robosuite camera configs (transport passes) |
| 33 | dreamdojo-gr1 (2 roots), groot gr1 (2 roots) | Fourier GR1 | 29 | 4 | `GR1T1_fourier_hand_6dof.urdf` | 1 ego | joints | as whole-body (close) | fresh clicks |
| 34 | rw-rl piper (11.6 h), agibot-world g2a-simulation (11.3 h, sim), interndata-a1-real a2d (8.5 h), hrdexdb xarm6 + hands (3 roots, 17 h, not attempted), xrobotwin sims (16 roots, 72 h) | various | ≈120 | 23 | delivered | various | joints (hrdexdb: xArm6 + Inspire/Allegro hands; xrobotwin: some commanded states) | drafts or none | hrdexdb: never opened (3 robot roots with 4 exo cameras each, a good static-camera case); xrobotwin: GT against the simulator configs |

Tail: 44 further groups of under 10 h each (73 roots, 145 h), mostly community-v3 single roots.

### Onboarded in this pass

- **2026-challenge-demos** (BEHAVIOR-1K 2026, Galaxea R1 Pro sim, 1,953 h): **passing on ground
  truth.** A small subset (all `meta/`, the first data file of 6 tasks, the RGB videos of 2) in
  `delivery/2026-challenge-demos/`. The recorded `robot2cam_pose` columns (per frame, OpenGL
  camera axes) give every camera; the mounts on `head_link` and the two gripper links match the
  2025 r1-pro mounts within 1 mm (same URDF, new state layout: finger joints mapped in the
  priors). Held out, 147 episodes over 6 tasks (~30k frames per camera) against the record:
  head 0.05 cm median (p95 0.38), wrists 0.29 cm (p95 0.7), 0.02°; state shift 0. Blind focals
  from a rig on 3 episodes: 307.4 / 385.3 / 385.4 px against the documented 306 / 388.6 px. The
  base is not recorded as a pose: its body-frame velocity columns (state 0-2, correlating
  0.98-1.00 with the base action) drive velocity odometry, not checked against ground truth.
  Every episode takes the fast route (1.3 CPU h for the dataset). Record:
  `priors/onboarding/galaxea__r1_pro.md`, '2026 challenge demos'.
- **robomind2/dual-franka-sim-a7e895337643** (23 h): **not solved.** Two facing Pandas, 4 static
  and 2 wrist cameras, no recorded cameras: a rig from bare priors (episodes 100 3000 6000
  9000) found no PnP start for the static cameras. Next: place them by eye (`r4r preview`) or
  picks, then rig; check the EE against its `eef_pose`.
- **robomind/franka-top-1280x720** (17 h): not started.

## UMI / handheld grippers

UMI datasets record each device's 6-DoF pose (metric) with a camera rigidly on it. r4r now
reads such a record as a **floating chain** (priors `floating`: six joints driven by the
recorded pose, any of the rotation kinds these datasets use), so the device is an ordinary
"robot" for every tool: `r4r fit` finds the camera's mount and the video lag, the description
draws the fingers, `r4r reconstruct` writes the usual columns (camera pose and intrinsics, `ee`
pose and opening) on the fast route, `r4r show` and the click checks work unchanged. Full record:
[`priors/onboarding/umi.md`](../priors/onboarding/umi.md).

**Which families are UMI** (verified from `meta/info.json` and the cards): fastumi-100k
(FastUMI, T265 + GoPro fisheye), hifi-umi-2k (SimpleAI UMI 4.0), vista-umi-5k (FastUMI Pro),
diverseumi-sample100 (bimanual handheld UMI with a static `exo` view, not posed in the finerobotics revision), iumi (Crobotia bimanual
UMI), data-scaling-laws (the original UMI, Chi et al.; one 224 px camera, pose as position +
axis-angle); also realomni-10kh (DAS gripper, 9,011 h), openneodata `umi-dual` / `umi-single`
(3,004 h), hy-embodied (2,165 h), daimon-infinity `ugripper-*` (1,083 h), primebot-challenge
`umi*` (201 h), soft-yubi-100h (YUBI grippers tracked by a Quest; its `top` camera is worn around the neck, not fixed) and
deform360's gripper roots (motion capture in a camera dome). Not UMI: wiyh and daimon `datadex`
(gloves on bare hands: egocentric human).

**Feasibility test (2026-11-18):**

| dataset | rotation reading (checked) | lag | camera mounts | output | check |
|---|---|---|---|---|---|
| fastumi single arm (186 h) | `rpy` (Rz Ry Rx); the intrinsic reading puts the camera 30 cm off the device with a 220 px focal | video 2 frames (100 ms) behind the record | one fisheye, 124.7 px; orientation within 9° over 4 episodes, translation ±8 cm | fast route, 12 episodes in 1.1 s | fresh own-finger clicks **4.4 px** (n 24, p90 8.8, all 24 checked ok) on 12 never-used episodes: mount orientation, lens, fingers and gripper mapping right; the trajectory is checked only by the fit's track residual (1.9 px), no second view |
| hifi-umi-2k (2,137 h) | `rot6d_rows` (UMI's convention); columns put the camera 57 cm off with 220 px | none | four hand fisheyes, 113-120 px; orientation within 2-4°, translation 2-13 cm; rig 1.43 px on 3 episodes | fast route, 16 episodes in 2.8 s | jaws modelled (opening from `gripper_angle_rad`), camera translations fitted on 40 checked jaw-tip clicks; fresh checked cross-hand jaw-tip clicks **7.1 px** (n 15, 13 never-used episodes; before 21.3 px): **passing**; left gripper alone 7.5 px (n 56, 49 fresh episodes) |
| realomni-10kh (9,011 h) | `quat_xyzw`; the fit puts the camera at the record's origin, on the URDF's `link_ca2`: the record is the gripper's base_link | video 1 frame behind | two wrist fisheyes; orientation within 1-3°, translation 0.2-1.7 cm; **focal bimodal** (~183 vs ~222 px, two gripper builds) | fast route with the delivered URDF (four-bar fingers from `gripper_m`) | lens build per episode and hand from the upstream camera_info (fx 198 / 240 px at 512) by the `lens_group` setup stage; lost poses NaN; fresh checked clicks: own fingertips 11.8 px (n 28), cross-hand **22.3 px** (n 11): **close**; cross-hand diagnosed (45 checked calibration clicks, 27.5 px): a time-varying inter-device tracking error (2.7 cm median, grows over the episode); timing, constant, per-session and per-episode corrections and the light-route relative solve do not remove it |
| openneodata umi-single (1,095 h) / umi-dual (1,909 h) | `rot6d` (first two columns, README); each hand re-based on its own start (nominal (0.15, 0, 0.17) at frame 0): the dual hands' relative placement is not recorded | video 1 frame ahead (`state_shift` +1) | one fisheye per hand, 290.9 px, ~8 cm behind the record's origin (`r4r fit`, single; dual held at it) | fast route, 0.46 CPU-s per episode with the checks | TCP and opening from checked own-tip clicks; fresh checked own-fingertip clicks single **16.0 px** (n 40, 26 episodes), dual per hand **15.9 px** (n 54, 34 episodes; the hands' relative placement is not recorded, dual not in production); no second view of the trajectory: **unvalidated** |
| soft-yubi-100h (99 h) | `rot6d` on `r1..r6` stored row by row (columns (r1, r3, r5), (r2, r4, r6)); the row reading wanders 0.3-0.4 m with focal 400-560 | video 4 frames (133 ms) behind | two wrist fisheyes, 330 / 325 px at 640x480 (`size`: some roots store 512x384); `top` worn around the neck: ignored | fast route, 0.74 CPU-s per episode with the checks | jaws and camera translations from 103 checked jaw-tip clicks; fresh checked clicks **14.2 px** (n 120, 52 never-used episodes in 4 never-used tasks: own jaw tips 14.2, cross-hand 14.1): **passing**, in production |
| diverseumi-sample100 (100 h) | `rotvec`; each wrist in its own SLAM chunk frame (bridged within a hand by the recorded local steps); the two wrists' frames differ (world gravity 20 deg apart) | none | two wrist fisheyes, 241 / 210 px, pitched ~19 deg from the record's frame | fast route, 0.74 CPU-s per episode | jaws per hand from 82 checked own-tip clicks; fresh checked own jaw tips **4.0 px** (n 80, 23 episodes); cross-hand 110 px: the hands' relative placement is not recorded in this revision: **unvalidated**, not in production (the later, gated upstream release has one world frame and the `exo` pose) |
| daimon-infinity ugripper-left / -right (1,063 h), dual (20 h) | `quat_xyzw`; Daimon DM-DataClaw, stereo + IMU VIO | none | one wrist fisheye per hand, 222-226 px, the 1920x1080 frame letterboxed (crop 0, 48, 512, 288); mount per physical device up to ~7° apart (majority held) | fast route, 0.71 CPU-s per episode with the checks | jaws in the camera frame from checked clicks (opening anchored at the 100 mm stroke), per-device encoder offsets; fresh checked own-jaw clicks **9.8 px** (n 89, 45 episodes); no second view: **unvalidated**; dual: own 10.2 px, cross-hand 64.8 px (the hands' recorded frames disagree), not in production |
| iumi (1,169 h) | `quat_wxyz`; the record is the Insta360 lens pose itself (`T_w_cam`), each side in its own world | none | one fisheye per hand at the record's origin; lens from the per-body source calibration (Mei → Kannala-Brandt, 143 px); TCP 14 cm | fast route + `crosshand` (`placement: worlds`: the right hand's world placed in the left's over time from the wrist views), 10.4 CPU-s per episode | fresh checked own-jaw clicks **5.3 px** (n 101, 56 episodes); fresh checked cross-hand jaw tips **8.3 px** (n 64, 35 episodes, p90 24.1): **passing** |

<img src="assets/stills/umi-fastumi-show.jpg" alt="FastUMI never-used episode 18148: the box fingers drawn over the real fingers, open and closed" width="100%">

<sub><b>FastUMI</b>, never-used episode 18148 (`r4r show --random`), fast route: the drawn fingers
(boxes) on the real ones, open and closing.</sub>

<img src="assets/stills/umi-hifi-rig.jpg" alt="HiFi-UMI rig overlay: the other hand's device drawn in each hand camera" width="100%">

<sub><b>HiFi-UMI</b>, rig on 3 episodes (1.43 px): columns left down, left up, right down, right up;
each hand's cameras draw the other device (axes and rod) at its gripper.</sub>

<img src="assets/stills/umi-hifi-jaws.jpg" alt="HiFi-UMI validation episode 70686 with the jaws drawn" width="60%">

<img src="assets/stills/umi-realomni-tips.jpg" alt="RealOmni: drawn fingertips of both hands on 6 never-used episodes" width="60%">

<sub><b>RealOmni</b>, 6 never-used episodes, both wrist cameras, fast route: own fingertips (red) and the
other hand's (cyan), nothing else drawn.</sub>

<sub><b>HiFi-UMI with jaws</b>, validation episode 70686 (fast route): the own jaws on the real
fingers in the up cameras, the other gripper's jaws on its beak.</sub>

**What is solid, what is not.** The pose record drives the cameras with the right rotation
convention and lag, and per-camera orientation and intrinsics are well determined (track
residuals 1.5-2 px). The **hand-eye translation** is weakly observable from a hand-held
camera's own tracks (2-13 cm between episodes): it needs a second view of the device. On
HiFi the other hand's cameras and the own jaws in view gave that second view: the up cameras
moved 7-12 cm, and the cross-hand jaw tips went from 21 to 7 px.

**Next steps.**
1. HiFi: done (jaws, translations from checked jaw-tip clicks, 7.1 px fresh; `priors/onboarding/umi.md`).
2. Static second view: hy-embodied tried (2026-11-18): one `cam_high` pose for the whole dataset
   fails on fresh clicks (27.2 px, n 22; setups differ): per-setup top camera next. Remaining:
   hy-embodied (`cam_high`, if static). soft-yubi-100h (`top` is worn) and diverseumi-sample100
   (`exo` not posed in this revision): done by own and cross-hand clicks instead (below). deform360 (dome): skipped, user decision (2026-11-18). Then the shared-frame bimanual ones by cross-hand clicks:
   realomni-10kh (9,011 h, done: `crosshand`), iumi (1,169 h, done: `crosshand` with `placement: worlds`,
   8.3 px fresh), openneodata umi-dual (1,909 h).
3. Hands recorded relative to their own start (FastUMI dual, vista-umi): the second hand's
   root as an episode-scope free body, solved per episode on the light route.
4. Head cameras without a pose (HiFi head stereo): per-frame PnP on the two drawn grippers, or
   NaN columns.
