# End-to-end verification of the ready datasets (2026-11-16)

Every dataset whose onboarding status row starts with "ready" (plus the ready stations of
abc-130k, AgiBot G1 and openneodata arx5/flexiv) was run end to end on a random sample, from
the delivered root to a merged twin. Nothing here is a full-dataset run.

**The bar (2026-11-18): 20 px.** A real dataset is good with a held-out click median ≤ 20 px at
512 px wide (≤ 3.9 % of a narrower native width, the old 2.3 % scaled by 20 / 15) on fresh,
blind-checked, representative clicks; p90 and the share over 30 px are reported with it.
*Close* is above 20 px up to 25 px (4.9 %), or under 20 px on older, unchecked or thin clicks;
*failing* is above 25 px. Sections dated before 2026-11-18 judge against the earlier ~15 px
(2.3 %) bar and keep their wording; `docs/status.md` (`experiments/status/build.py`, `BAR_PX`)
applies the new one. Moved to passing by it: AgiBot g1-cohort-04 (2,620 h, 15.1 px), robomind2
agilex-5b28 (392 h, 12.5 px), fractal (351 h, 2.4 % of 320), ActionNet (156 h, 13.2 px),
DreamDojo whole-body (88 h, 19.9 px), Kai0 task_b--dagger (13 h, 18.0 px): 3,620 h. Moved from
failing to close: PrimeBot (532 h, 23.4 px), hiw-500 (378 h, 4.8 %), lane104 (55 h, 22.7 px),
deco50 body35 (45 h, 20.4 px), humanoid-everyday h1 (15 h, 23.0 px). Under 20 px but still close
because the clicks are unchecked, older or thin: molmoact2 (15.7, unchecked), Kai0 `*--base`
(17.3, unchecked), Kuavo lane100 (18.4, unchecked), g2-cohort-02 (18.3, n 9), LingYu (weak
check), petaldex, Full Folding (older).

## Held-out click validation of the real datasets (2026-11-16)

The overlays below were read by eye. Clicked points on held-out episodes measure them, and
**no real dataset holds at the bar of ~15 px median** (about 2.3 % of the image width, the
cobot lanes' 640 px bar scaled). Simulated datasets are covered by the ground truth below.

**Method** (`python -m r4r.viz.clicks`, `src/r4r/viz/clicks.py`):
1. `sample`: ~10 random episodes spread over data files and stations, without any episode
   that a rig, picks or check in the onboarding record used.
2. `r4r reconstruct … --episodes … --uncalibrated nan` (CPU, commit `5234868`/`698201f` priors).
3. `make`: per episode, one scene-view moment (the gripper farthest from where it started,
   inside the image) and one wrist-view moment showing the other arm (bimanual). The raw frame is
   saved with a pixel grid and a zoom, with nothing drawn.
4. One real fingertip is clicked per target, under the **visibility rule** below, and `score`
   measures the error:
   - to the nearer drawn jaw point `TCP ± y·w/2` (the opening recorded);
   - to the open jaw line when the opening is constant;
   - hiw-500 has no EE columns, so its clicks are scored on the flange point.
   Projection is OpenCV on the twin's columns, independent of r4r's camera code.
5. `score` also moves the drawn points along the approach axis and reports the error at the
   median best shift. A large drop at one consistent shift means the TCP depth (the
   description's gripper length) is wrong, not the camera.
6. Click noise is about 5-10 px: grippers are often small, blurred or in fisheye views.

**Visibility rule (2026-11-17; every click set).** A target is valid only when the clicked point is
the tip of a finger or jaw of the target arm and that tip itself is visible in the frame.
- *Skipped:* the tip is behind an object, a lid, cloth, the other arm or the gripper's own body;
  it is out of the frame; or the gripper is too blurred, dark or small to tell its tip from its
  housing, camera or a held object.
- *Not a reason to skip:* a large error, or a tip that is visible but far from the drawn point.
- *How it is decided:* on the raw crop, with nothing drawn. When the tip is not clearly visible,
  check the same frame of a second camera: the arm's own wrist camera for a scene target, or a
  scene camera for a wrist target. That view shows what the fingers hold and where they are, for
  example on a lid's far edge, inside a curtain, or around a handle. The decision does not look at
  the drawn points.
- *Recorded:* a skipped target keeps its old click (`click_old`, `click_old2`) and a `note` with
  the reason. A re-click is only made when the old click was on another part, such as the camera
  box, the housing, or a held object.
- *Reviewing an old set:* crops with the click only and no drawn points
  (`verify/push/code/crops.py`, `BLIND=click`); `BLIND=1` for fresh clicks.
- Applied to galaxea-open-world, realsource-world and robomind ur5e-real on 2026-11-17 (see
  "Held-out push"). Older sets used "hidden or ambiguous ones skipped" without the second-camera
  check; their medians may include hidden-tip clicks.

Clicks, targets and drawn points, one JSON per dataset:
`/e/scratch/reformo/blanchon1/r4r-cache/verify/clicks/<family>__<dataset>.json`.

| dataset | h | n (skipped) | median / p90 / max px | image | % width | TCP shift → median | verdict | pattern |
|---|---|---|---|---|---|---|---|---|
| airoa-moma-5k (HSR) | 5025 | 8 (1) | 36.9 / 70.8 / 108 → 21.7 / 37.6 / 39.8 (fingertips) → **15.8 / 34.2 / 34.4** (per-unit head mounts) | 512×384 | 3.1 | −2 cm → 27.4 (before) | ~pass (14.6 px on the 6 fingertip clicks; 2 clicks are off the fingertips). Second held-out set (2026-11-17, 27 visible-fingertip clicks on 17 robots): 18.4 → 17.4 px (hsrb 23.0 → 17.4, hsrc 15.5 → 19.8 worse); both sets 18.9 → 17.2 px (n 35); with wrist_roll +0.62° and head focal 425.6 fitted on training clicks (2026-11-17): **15.6 px** (n 35, not yet ≤ 15) | the jaw model drew open fingers 4.7 cm too far (fixed: fingertips). One head mount per HSR unit (46 of 50 units, 4,617 h) from DINO hand offsets pooled over 24 episodes per unit (`priors/onboarding/toyota__hsr.md`, "Per-unit head mount from DINO"); 47 other fingertip clicks 21.0 → 13.4 px |
| agibot-world g1-cohort-04 | 2620 | 23 (7) | 71.1 / 122 / 146 | 512×384 (fisheyes 512×410) | 13.9 | +10 cm (scan edge) → 27.6 | fail (20.4 px after the hand fix) | top_head 71 px, drawn 1.3-1.6× farther from the image centre than the real grippers (the gripper is longer than described, not the focal: +10 cm → 19 px); hands seeing the other arm 98 px; fisheyes 20-46 px; jaw points at the jaw roots (TCP short); lag ±45 frames ruled out. After the wrist-section and hand-mount fixes (2026-11-16, n 32 with 2 re-clicks and 9 added hand clicks): 20.4 px, 17.0 without the 2 episodes whose state does not match the video; still fails, mainly on the hand views of the other arm (below) |
| abc-130k abc-640x480 | 1752 | 21 (19) | 17.4 / 42.0 / 54.0 | 512×384 | 3.4 | +1 cm → 17.5 | fail | top 16.4 px (n 14), wrists 26.9 (left 38). Per station (top / wrist): 2: 17; 8: 16; 9: 54; 18: 17; 19: 21, 16 / 17; 22: 7 / 14; 24: 10; 26: wrist 42; 27: 15 / 34; 29: 8 / 26; 30: 10 / 27; 31: 20; 35: 24 / 47; 37: 41 |
| abc-130k abc-848x480 | 723 | 19 (11) | 17.0 / 49.4 / 54.8 | 512×290 | 3.3 | +3 cm → 15.7 | fail | top 14.1 px (n 12, holds); wrists 46.5 (left 47.8): the wrist mounts |
| molmoact2-yam bimanual-yam | 704 | 10 (10) | 35.6 / 113 / 115 | 512×288 | 7.0 | −5 cm → 31.7 | fail | top 25.2 px (per-episode light solve), wrist views of the other arm 114 px |
| openneodata arx5 (8 stations) | 660 | 7 (13) | 24.1 / 69.5 / 137 | 512×384 | 4.7 | +1 cm → 24.0 | fail (low confidence) | third view 16-25 px in no common direction (light solve per episode); one wrist 137 px |
| g2-cohort-01 | 516 | 18 (12) | 29.6 / 85.2 / 148 | 512×320 / 410 / 422 | 5.8 | +4 cm → 26.9 | fail | top_head 41 px, hands 27, head fisheye 14; per episode (cart episodes 1696, 10102, 26517 and 5166 worst: problem 8) |
| droid | 512 | 18 (2) | 13.4 / 86.6 / 109 | 320×180 | 4.2 | +3 cm → 12.9 | fail (% width) | 6 of 9 episodes 3-17 px; 29119 and 74644 (recorded calibration, not flagged) 80-110 px, 27915 (flagged, light solve) 57-86 px: exterior pose wrong per episode |
| galaxea-open-world r1-lite | 484 | 11 (6) | 24.4 / 32.1 / 49.9 → 20.5 / 37.2 / 49.9 (4 re-clicks, head pitch) | 512×288 | 4.0 | +1 cm → 20.7 (after) | fail → **holds (2026-11-17): 13.7 px, n 34** | 4 of 8 head clicks were off the jaw tip (re-clicked: 21.0); head pitched 2.46° (description fix): head 18.6 px, 6 fresh held-out head clicks 16.0 → 12.4; wrists 32. 2026-11-17: 2 more misclicks reviewed, 12 fresh episodes: 13.9 px over 25 clicks; 9 more visible-tip clicks on 42 new episodes (12.9 px): 13.7 px over 34 ([below](#held-out-push-2026-11-17)) |
| flexiv-rizon4 (1 station) | 412 | 10 (0) | 50.4 / 70.1 / 72.1 | 512×384 | 9.8 | +10 cm → 11.6 | fail | all drawn 45-70 px above the fingertips, flange clicks 2-11 px: the description's gripper ~10 cm shorter than the real one |
| actionnet (GR1-T1, 2026-11-16) | 156 | 10 (0) | 31.8 / 68.4 / 72.3 → 18.7 / 38.9 / 63.9 (finger units, recorded intrinsics) | 512×320 | 3.6 | — | fail | head fisheye; per-episode head error (episode-wise rotation spread 3-4°); `priors/onboarding/fourier__gr1t1.md`, "Head camera 2026-11-16" |
| dreamdojo-gr1 whole-body (2026-11-16) | 88 | 10 (0) | 18.9 / 37.1 / 44.6 → 16.5 / 32.0 / 32.7 (head yaw +2.6°) → 15.0 / 32.1 / 33.1 (thumb pitch reversed) | 512×320 | 2.9 | — | at the bar (borderline) | per episode, as ActionNet |
| humanoid-everyday g1 (2026-11-16) | 16 | 6 (4) | 43.4 / 52.3 / 55.4 | 512×384 | 8.5 | — | fail | Dex3 fingertips (new preset `dex3_*`); head mount by eye, not fitted |
| humanoid-everyday h1 (2026-11-16) | 15 | 8 (2) | 23.0 / 37.4 / 53.2 | 512×384 | 4.5 | — | fail | was "ready" from overlays; not fitted yet |
| hiw-500 head refit (2026-11-16) | 378 | 7 head | 10.0 / 22.6 → 6.8 / 13.9 (head rotation + focal 145.45 from 45 clicks) | 256×192 | 2.7 | — | fail, near the bar (2.3 %) | head only; wrists unchanged |
| hiw-500 | 378 | 10 (5) | 11.0 / 31.8 / 41.5 | head 256×192, wrists 512×384 | 4.3 | — | fail (% width) | flange point: head drawn 7-22 px above in 5 of 7 (≈ 26 px at 640), wrist views of the other arm 29-38 px low |
| realsource-world | 341 | 15 (4) | 14.8 / 120 / 218 | 512×288 | 2.9 | +1 cm → 13.0 | fail (% width, borderline) → **holds (2026-11-17): 14.0 px, n 27** | head 14.8 px (max 25); hand cameras 4 of 6 within 28 px, 2 at 181-218 px (18189, 20401: misclicks on the other arm's camera box, not wrong records). 2026-11-17: 1,819 off records repaired, right arm base per station from the upstream hand-eye, 10 fresh episodes: 14.0 px over 27 clicks ([below](#held-out-push-2026-11-17)) |
| robomind2 agilex-5b28 Piper | 333 | 12 (3) | 59.8 / 96.9 / 205 | 512×384 | 11.7 | +6 cm → 38.9 | fail | drawn above the real jaws in front and wrist views at every station; 17882 ~200 px (held front camera off) |
| g2-cohort-02 | 198 | 10 (5) | 20.0 / 38.3 / 43.1 | 512×320 / 410 / 422 | 3.9 | +6 cm → 11.6 | fail | mostly TCP depth (omnipicker_g2) |
| rw-rl r1lite (5 datasets, pooled) | 165 | 10 (10) | 15.1 / 57 / 59 → 14.1 / 50.2 / 58.8 (head pitch) | 512×288 | 2.8 | per dataset, signs differ | holds at the bar (borderline) | top views 5-16 px after the head pitch fix, outliers tissue 403 (49) and 1712 (31), plug 239 wrist (59) |
| openneodata aloha | 157 | 7 (10) | 54.9 / 228 / 234 | 512×384 | 10.7 | +10 cm → 62.9 | fail | third view (light solve per episode) 45-68 px off on most; 2 clicks ~230 px |
| robomind agilex-real | 59 | 16 (4) | 55.9 / 75.5 / 80.3 → 12.8 (10 scene clicks) | 512×384 | 10.9 | +6 cm → 42.0 | pass (scene view, 2026-11-16) | the front camera was 15° too pitched down (rig agx2); refitted from 33 other fingertip clicks on 11 episodes (`priors/onboarding/agilex__cobot_magic.md`, "Arm-side test"); wrist clicks not re-scored |
| robomind ur5e-real | 36 | 11 (0) | 19.4 / 27.6 / 61.7 → 15.6 (gripper coupling) | 512×384 | 3.8 | +4 cm → 15.4 | fail → **holds (2026-11-17): 14.4 px, n 12** | drawn 10-30 px above; part gripper length. 2026-11-17: 6 of 11 clicks had the tips in a held object (the 67 px one, 4846, was on a finger knuckle; its session camera is right), 7 fresh clicks ([below](#held-out-push-2026-11-17)) |
| rdt-ft-data | 30 | 11 (9) | 44.3 / 71.1 / 79.8 | 512×384 | 8.7 | 0 cm → 44.3 | fail | cam_high 34 px in a different direction per room (one held pose for every room); wrists 67 |
| xvla-soft-fold | 26 | 13 (7) | 22.1 / 68.1 / 98.0 | 512×384 | 4.3 | +2 cm → 20.1 | fail → **holds (2026-11-17): 11.7 px, n 17** | cam_high 2-9 px on 5 of 10 episodes, 19-25 px on most others; wrists 22-73 px. 2026-11-17: 5 clicks on tips buried in cloth skipped, 9 fresh (17.5 px); Piper j2/j3 joint-zero convention (+2.04° / −2.04°, from the recorded eef): 11.7 ([below](#held-out-push-2026-11-17)) |
| g2-cohort-03 | 6 | 5 (4) | 12.8 / 23.3 / 26.0 | 512×320 / 410 | 2.5 | +8 cm → 7.8 | holds in px, 5 clicks only | TCP depth |
| openneodata ur5e (station stack-cups-reversely-A, partial) | ~1 | 10 (0) | 34.5 / 46.7 / 51.2 | 512×384 | 6.7 | +5 cm → 10.3 | fail | all drawn up-right of the fingertips: gripper length |
| robocoin lane103 (earlier) | 62 | 7 | 12.5 / — / 27 | | | | holds | `priors/onboarding/agilex__cobot_magic.md` |

**Hours.** Holding: lane103 (62 h) and g2-cohort-03 (6 h, 5 clicks), about 68 h. Failing:
about 15,100 h of real data by dataset hours (flexiv's ready part is one station of ~9 h, arx5
660 h is its 8 calibrated stations). Of these, abc-848 top (723 h) and realsource-world head
(341 h) are at the line and fail on their wrist or hand cameras.

**Patterns:**
- **The gripper drawn short of the real fingertips: TCP depth or gripper length.** At one
  shift for the whole dataset the error mostly goes: flexiv (+10 cm), openneodata ur5e
  (+5 cm), g2-cohort-02/03 (+6/+8 cm). It also accounts for part of the error in
  agilex-real, agilex-5b28 and g1 (+6 to +10 cm, ~40 / 28 px left). The cameras of these
  datasets are better than the plain numbers say; the twin's EE points are not.
- **Per-episode or per-session camera error.** droid (a third of episodes, recorded or
  light-solved), airoa-moma head, g2-cohort-01 (cart), molmoact2, openneodata arx5 and aloha
  (light-solved third views 16-68 px), rdt (one cam_high for many rooms), ur5e-real sessions.
  The keyframe check (`check_px`) did not flag droid 29119 and 74644 (80-110 px off).
- **Not focal: g1-cohort-04 top_head.** The drawn points sit 1.68× (median) farther from the
  image centre than the clicks. Moving them +10 cm along the approach axis brings this to 1.15×
  and the error from 71 to 19 px. In the mesh overlays the drawn wrists sit on the real wrists,
  and the TCP lands at the base of the real gripper, about 10 cm short of its jaw tips. The
  description's OmniPicker meshes end 1 cm past the TCP. So the real gripper is longer than the
  description, and the focal is not the cause. The 0.755 aspect is right: the square wall
  sockets measure about 0.78 wide-to-high in the delivered frames.
- **Wrists:** abc-848 and abc-640 left wrists (38-48 px), molmoact2 (114 px), hiw-500,
  agilex wrists; realsource-world 2 per-episode hand records far off.
- Not far-reach only. Lag was scanned on agilex-real (±20 frames) and g1 (±45): no effect.

**Audit for a pipeline-wide error (2026-11-16): none found.** The held-out failures come from
each dataset's description (gripper length), its camera records or its camera mounts. Neither
the frame geometry, the projection, the timing nor the scorer explains them. The checks:
- *Frame geometry.* Every clicked camera of the 26 click sets was scanned for black bars, at
  up to 3 clicked frames each. None has letterbox or pillarbox bars; only the dark edges of
  the fisheye images show up. Real datasets take a `focal` at the video resolution with the
  principal point at `((W−1)/2, (H−1)/2)`. Only simulated priors use recorded intrinsics
  columns. `resize_intrinsics` follows the pixel-centre convention.
- *Projection.* `camera.project` matches `cv2.projectPoints` (k1 k2 k3, non-square pixels,
  off-centre principal point) to 3e-5 px. It matches `cv2.fisheye.projectPoints` to 1e-6 px.
  `camera.rays` inverts it exactly for every point that lands in the image.
- *Timing.* Checked on g1, droid, flexiv, agilex-real, airoa, realsource, abc-640 and
  molmoact2: each episode's decoded frame count equals its state rows, with no gaps and no
  start offset. `keyframes` (seek) returns the same frame as a straight decode (offset 0 on
  g1, agilex-real and droid).
- *Recorded calibration, no solve.* g1 runs the fast route, so its overlay comes straight
  from the records; the click set reproduces exactly from a fresh reconstruction (median
  71.1 px). The bad DROID episodes 29119 and 74644 draw the whole arm displaced: DROID's own
  per-episode extrinsics are wrong there. Swapping the exterior_1/2 poses does not fix them.
  The left-lens column is used.
- *Scorer.* The scorer's drawn points come out equal to a fresh reconstruction's. The
  description's jaw meshes end 0-1 cm past each preset's TCP, so a fingertip click is
  compared with the drawn fingertip to within about 1 cm.

**Gripper lengths fixed (2026-11-16).** These rows are re-scored on the same clicks. Each
dataset's episodes were reconstructed again with corrected descriptions, using
`python -m r4r.viz.clicks redraw SHARD CLICKS.json OUT.json`, then `score`. No camera was
re-solved: G1 and openneodata hold their cameras, and the others keep their priors.

| gripper (datasets) | real hardware | change | dataset: median px before → after |
|---|---|---|---|
| AgiBot G1 OmniPicker (g1-cohort-04; also robocoin lane06/lane10, interndata-a1-real a2d) | OmniPicker, 153 mm mount face to closed tips (vendor manual; the description's gripper ends at ~153 mm too). A ~10 cm black wrist section between link7 and the gripper: AgiBot lists six-axis wrist force sensors on both arms. The hand camera sits on it. | `descriptions/agibot__g1/G1_omnipicker_wrist_ft.urdf`: fixed body `gripper_[lr]_flange_link` where the gripper base was, gripper base 10 cm further out; hand cameras moved onto the flange link (their mounts unchanged) | g1-cohort-04: 71.1 → 27.6 (top_head 71.1 → 19.3, hands 98 → 64, fisheyes 25 → 18) |
| AgiBot G2 (g2-cohort-01/02/03, rw-rl g2 ×7) | long black jaws; wrist stack not identified | `descriptions/agibot__g2/G2_omnipicker_real_wrist.urdf` (the simulated G2 keeps `G2_omnipicker_fixed_dual.urdf`): spacer `arm_[lr]_end_spacer_link`, gripper base 7 cm out; hand cameras on the spacer | 02: 20.0 → 8.3 (top_head 24.3 → 5.7, but wrist views of the other arm 19.7 → 44.5, n 2); 03: 12.8 → 7.4; 01: 29.6 → 26.4 (top_head 41 → 34: the per-episode cart error remains) |
| openneodata Flexiv Rizon 4s | OpenNeoData's own long black gripper with gel visuotactile fingers (upstream README). No published dimensions. | `descriptions/flexiv__rizon4/Rizon4_openneodata_gripper.urdf`: the stand-in Robotiq 10 cm out from the flange | flexiv-rizon4: 50.4 → 11.6 (p90 70 → 13.5) |
| openneodata UR5e | the same gel-finger gripper | `descriptions/ur__ur5e/ur5e_openneodata_gripper.urdf`: Robotiq 5 cm out from tool0 | ur5e (stack-cups-reversely-A): 34.5 → 10.3 (p90 47 → 29) |
| RoboMIND UR5e Robotiq 2F-85 (ur5e-real; also failure-ur-4rgb) | Robotiq 2F-85 on its coupling (silver ring, Robotiq knuckles in the wrist view). The description mounts it on tool0 with no coupling. tool0 to the grasp centre is about 174 mm with the coupling; the description's TCP is 149 mm. | `descriptions/ur__ur5e/ur5e_robotiq_coupling.urdf`: Robotiq 2.5 cm out from tool0 (the coupling). The clicks' best is +4 cm: 15.4 px median, but p90 36. | ur5e-real: 19.4 → 15.6 (p90 27.6 → 27.8) |

After the fix, the clicks' best extra shift is 0 to +2 cm everywhere: no gripper is left short.
The flange-to-tip lengths come from the clicks. For the OmniPicker and the Robotiq, the vendor
dimensions confirm the gripper itself (no change) and leave the spacer or coupling as the
missing part. The G1 overlay (episode 118657, top_head) draws the gripper body on the real one
past the black wrist section, and the jaws on the real jaws. In the G2 hand view, the drawn
jaws now sit on the real ones instead of at the image edges. On flexiv, the Robotiq stand-in's
tips are on the real gel fingertips. None of these descriptions is used by a simulated dataset:
genie-1, g2a-simulation and xrobotwin keep their own. Their ground-truth checks are unchanged.

**Galaxea R1 Lite, 2026-11-16** (`priors/onboarding/galaxea__r1_lite.md`, "Held-out diagnosis";
42 one-time calibration clicks on 27 episodes of all 16 units, 6 fresh held-out clicks):
- Four of the eight galaxea-open-world head clicks were on the D405 box, the wrist housing, a
  held object or the camera, not on the jaw tip. Re-clicked (old values as `click_old`): 21.0 px.
- The head stereo pair sits 2.46° more pitched down than the description says. Fitted on the
  calibration clicks, the pitch agrees on disjoint halves (2.7° / 2.2°); yaw, focal, principal
  point, joint offsets, arm base poses, gravity sag and TCP length do not hold out. Written as a
  corrected description (`descriptions/galaxea__r1_lite/r1lite_head_pitch.urdf`) for all 19 R1
  Lite priors files. galaxea-open-world 21.0 → 20.5 px (head 19.9 → 18.6; fresh head clicks
  16.0 → 12.4); rw-rl pooled 15.1 → 14.1.
- No per-unit pattern was shown (16 units, `source/raw_file_name`), and no lag. In paired
  left/right clicks the stereo disparity matches on 10 of 15 frames; the remaining head error
  is per frame (arm pose), mostly a few close-range frames. Wrist views of the other arm (32 px)
  and the rw-rl-hil / lane03 sets were not clicked.

**HSR (airoa-moma-5k), 2026-11-16.** Two causes, found with 42 fingertip clicks on 27 other
episodes (`priors/onboarding/toyota__hsr.md`, "Held-out diagnosis"):
- HSR's fingers swing on arcs, so the parallel-jaw points `TCP ± y·w/2` put open fingertips
  4.7 cm past the real ones. The `hsr` preset now gives `fingertips` (the scorer uses them), and
  the priors clip the hand motor to [0, 1.24] (past contact it squeezes its springs and the
  description's fingers crossed). Same clicks: 36.9 → 21.7 px median.
- The rest is per HSR unit (`source/hsr_id`, 50 units). No dataset-level head, tilt, focal, lag,
  lift or arm-joint parameter improves the held-out clicks, while a head-mount rotation fitted on
  one episode of a unit fixes another episode of that unit (hsrb55 22 → 8 px, hsrb045 34 → 4 px).
  Needed: a head-camera mount per unit (stations by `hsr_id`, now in an episodes table), solved
  automatically per unit. `r4r rig` with the head mount refined (focal held) does not agree with
  the clicks on the two check robots (hsrb045 33 → 28 px, hsrb55 20 → 25 px; 1.1-1.6 px rig
  residuals), so it was not run on all 50.
  Two of the 8 held-out clicks are not on a fingertip (a held bottle's top, a dark blob).

**G1 hand cameras (2026-11-16).**
- *Cause.* The delivered hand extrinsics are forward kinematics of the delivered description
  times a per-episode mount. That frame is the old gripper base, which is
  `gripper_[lr]_flange_link` now. The wrist-section fix did not double-count anything. The
  records themselves are wrong, though. Between calibration families they move the camera by up
  to 6 cm on the gripper (episodes 31457 and 120091 against 0 and 56976), but the own jaws sit at
  the same pixels in every episode. The real camera is about 3 cm further out along the gripper
  and 2 cm further off its axis than the records say. It rides on the gripper housing (the grey
  D405 box).
- *Fix.* Each hand camera gets one dataset-level mount on `gripper_[lr]_base_link`, fitted once
  from clicks on 20 episodes that are not held out: 42 own-jaw tips and 28 other-arm jaw tips,
  with 6 degrees of freedom. The fit leaves own jaws at 4-7 px and other-arm tips at 10-12 px
  (`r4r-cache/onboarding/mobile-wheeled/scratch/g1_handfit.py`, clicks in
  `verify/clicks/calib/agibot-world__g1-cohort-04.hands.json`). The hand rows were dropped
  from `g1-cohort-04.episodes.parquet`. The per-episode top_head rows stay: a dataset-level
  top_head scores 29.5 px against 15.9. robocoin lane06/lane10 and interndata-a1-real a2d take
  the same mounts. In the a2d preview, the hand views now draw the own jaws on the real ones at
  the bottom edges.
- *Held-out clicks.* Two misclicks were corrected: 118657 top_head was on the remote's far end
  and 119164 top_head on the jar. The old values are kept as `click_old`. Nine other-arm clicks
  were added from the episodes' second hand camera, so n is 32. Before → after on the same
  clicks: hands 48.4 / 54.1 → 17.8 / 35.3 px (left / right); the first 5 hand clicks 64 → 17.
  All: 21.8 → 20.4 px. Scene: 16.4 (top_head 15.9). Excluding 96635 and 23969 (below), the
  median is 17.0 px (n 27): scene 15.2, hands 30.5 (n 12). **Still fails.**
- *What is left.* (1) The hand views see the other arm at 0.3-0.5 m, so a 3-4 cm error of the
  two arms' kinematics comes out at 25-50 px there. That is the same 3D error the head views
  show at about 15 px. The errors point in no common direction, so no single mount removes them.
  (2) In episodes 96635 and 23969, the arm state does not match the video at all; the cameras
  are not the cause. The hand-camera image motion against the own arm's joint speed has a
  correlation of 0.6-0.85 in normal episodes. Here it is below 0 for the arm that moves, at any
  offset or time scale. In 40 random episodes, 4-5 show the same pattern (about 10-15 %,
  inferred). A check like this could flag those episodes.
- Video: `r4r-cache/verify/g1-cohort-04_57991_handfix.mp4` (held-out episode 57991, priors only). Read at t 100 and 330: in both hand views the own jaws
  are drawn on the real ones along the bottom edges, and the other arm on the real arm. In
  top_head, the arms and grippers are drawn on the real ones.

**G1 arm kinematics from clicks (2026-11-16): nothing to correct at the dataset level.**
- *Clicks (not held out).* 44 new random episodes (`verify/g1hand/kin_episodes.txt`) were added.
  The state/video check flags 4 of them (28325, 46303, 88082, 169413); those and 13647 (an
  ambiguous arm) were left out. That leaves 98 top_head jaw tips on 42 episodes, plus the 70
  hand clicks of the hand-mount fit (`verify/clicks/calib/agibot-world__g1-cohort-04.top_head.json`).
- *Fit.* The script is `scratch/g1_kinfit.py`: Gauss-Newton on pixel errors with a Huber loss,
  and the camera poses held per episode as reconstructed. It fits the hand mounts jointly with
  one of the following, each fitted on even and odd episodes separately:
  - 7 joint offsets per arm: left j2/j4/j6 and right j2/j4/j6 agree between the halves, the
    other joints do not.
  - joints 2, 4 and 6 only: left j4 +2.8/+4.0°, j6 +2.1/+2.8°; right j4 −2.9/−4.0°, j6
    −2.1/−3.7°. These agree within 1σ and mirror between the arms. Training top_head error goes
    from 20.0 to 15.3 px.
  - each arm's root pose: the halves disagree by up to 5 cm.
  - one dataset-level top_head mount: the halves disagree by 5 cm in y.
- *Held-out* (n 27, without the 2 mismatch episodes; before: 17.0 px, top_head 15.6, hands
  17.4 / 33.9, fisheyes 14.0):
  - j2/4/6 offsets plus refitted hand mounts: 20.6 px, with top_head 18.9 and fisheyes 17.0.
    Worse.
  - dataset-level top_head mount: 17.3 px, top_head 16.9. No better.
  - refitted hand mounts alone: hand_left 22.4 against 17.4. Worse.

  None was adopted; the priors are unchanged.
- *Why.* The top_head error is per episode, not per arm. Within an episode, clicks deviate
  10.9 px (median) from that episode's mean error. The episode means spread 21.8 px (median).
  The rig refinement of 8 episodes (`g1/rig10b.pt`) also gives a different top_head orientation
  per episode, up to about 5° of yaw. At 256 px focal, that is 15-20 px. The remaining error is
  in the per-episode head pose (calibration or head-joint offsets per session). Arm kinematics
  do not explain it. A held dataset-level value cannot remove it; a per-episode automatic
  solve could (not tried here).
- *State/video-mismatch episodes, reported apart:* held-out 96635 and 23969, 5 clicks at
  157 px median.
- G2 wrist views of the other arm got worse on 2 clicks.
- Piper (another agent's): the clicks put the real fingertips about +5 to +6 cm past the drawn
  ones. That is agilex-5b28 +6.2 cm (IQR 4.8-7.8) and agilex-real +5.3 cm (4.4-7.9), leaving
  38-42 px. The `piper` preset TCP is 0.1358 m.

### DROID per-episode exteriors (2026-11-16)

DROID's per-episode exterior records are wrong in a large share of episodes, and most of the
wrong ones can be replaced by another record from the same day. Scripts and results are in
`r4r-cache/onboarding/franka-real/droid-ext/`; the repair is `priors/droid/repair_exteriors.py`.

- *How many.* A random sample of 238 episodes was reconstructed from the records (fast route,
  `--check off`), then `r4r check` was run on it. 44 % of episodes have an exterior whose
  motion estimate is above 15 px, and 32 % above 30 px. This happens in every lab, not only
  TRI. The motion check agrees with DROID's own validation: episodes whose two exterior poses
  DROID marks `GT` (IoU-validated, KarlP/droid `cam2base_extrinsic_superset.json`; 45 in the
  sample) are flagged in 2 %, and episodes DROID never validated in 55 %.
- *Pattern.* The bad records are not swapped left/right lenses, units, or exterior 1/2 swaps
  (tried). They are usually the calibration of another setup from the same day. At TRI
  (collector 52ca9b6a, 24 % of DROID), one house's session switches between up to ten exterior
  calibrations minute by minute: 72 % of TRI's joined episodes are in such days, against ~0 %
  in every other lab. DROID's own re-estimates (`Pred`) for those episodes land 1-3 cm from
  another of that day's records, not near the episode's own record. Neighbouring episode
  indices are not neighbours in time: the port shuffles them. `publisher.date` holds the
  collector id. Episodes are joined to DROID's ids (lab + collector + time) by collector and
  the three language instructions, which works for 75.5 % of episodes.
- *Detection.* The motion check of `r4r check` is used alone. A camera fails above 15 px when
  the shift's gain is at least 0.1. Against both click sets drawn with the records (38 camera
  rows, 17 above 15 px by the clicks): AUC 0.98 (0.94 on the earlier 9 episodes, 0.99 on the
  12 new ones); the rule finds all 17 and flags 2 of the 21 good ones, both near the line
  (clicks 13.3 and 14.5 px, motion 23 and 33 px).
- *Repair* (`r4r.checks.candidates`). Each failing camera's candidates are the distinct records
  of the same collector and day (or the same building when the day is unknown), plus DROID's
  re-estimates from that day. Every candidate is drawn on the same frame pairs. A candidate
  passes with a motion shift of at most 8 px and a support (the share of image change inside
  the drawn robot) of at least 0.3; the one with the most support replaces the record. A
  failing camera with no passing candidate is written NaN. In the sample, 69 % of the exterior
  cameras keep their record, 21 % are replaced and 10 % are set to NaN (6 % of failing cameras
  have no candidate at all).
- *Held-out clicks.* The clicks were never used to choose anything, and the thresholds were
  set before any repaired episode was scored.

  | clicks | records | repaired |
  |---|---|---|
  | the 9 earlier episodes (n 18) | 16.5 / 90.1 px (fast route, records) | **6.5 / 10.8 px** (2.0 % of the width) |
  | 12 new random episodes (n 20, `clicks/droid__droid_heldout2.json`) | 11.4 / 43.9 px | **7.0 / 16.3 px** (2.2 %), n 16: 4 clicks fall on 3 cameras written NaN (9379 both, 53123 and 5890 exterior 1) |

  Medians / p90 at 320 px wide; both sets together 6.8 px (2.1 %, n 34), under the 2.3 % bar.
  The repaired table was built as the full run would build it (records, `r4r check`, scan,
  apply), then the 22 episodes were reconstructed on the fast route (`--check off`; `auto` gives
  the same medians). The `auto` fit check still sends 5 of 22 to the light solve. robointer-droid,
  reconstructed from its own table through the episode map, gives the same numbers on the same
  clicks. After the repair `r4r check` reads all 22 episodes at 0-7 px except 68349 exterior 2
  (15 px: a record the scan had kept at 14.8 px, clicks 18 px) and 18496 exterior 1 (below).
  The scan re-scores the record on every second moment of the check, so a camera near 15 px can
  pass one and fail the other (68349: 15.3 in `r4r check`, 14.8 in the scan). Two scans of 29119
  (the clicks test and the sample) scored its record 74.9 and 82.8 px and picked different
  records (5.7 and 6.7 px).
- *Known failure.* In 18496 (exterior 1), the pick is a record 8.7 cm from the old one. It
  scores 3 px on motion but draws the gripper 25-31 px low. The arm moves mostly vertically
  there, so a vertical offset barely changes the motion overlap. Edge alignment disagrees on
  that pick (134 px), but it disagrees on two right picks as well (74644, 83693), so it is not
  used as a veto.
- *Overlay videos* (`droid-ext/video/`, the drawn outline over both exteriors): in 29119 and
  74644, the record draws exterior 2 far from the arm all along (74644: about half the image
  away). The repaired poses draw the outline on the arm and gripper at all four moments read
  in both views. On the final table (`*_final.mp4`): 68349 exterior 1 (replaced) on the
  gripper; its kept exterior 2 a little left of the arm all along. 53123 exterior 2 (DROID's
  re-estimate) on the arm, and exterior 1 is not drawn (NaN). 29119 exterior 1 (a different pick
  than in the earlier test, motion scores 5.7 and 6.7 px) draws the gripper ~25 px low at the
  end: the same vertical ambiguity as 18496.
- *Hours* (sample, weighted by episode length): both exteriors calibrated in 82 % of episodes
  (~434 h of 512, ±5 % at 95 %), at least one in 97.5 % (~501 h); 31 % of episodes have at
  least one exterior replaced and 18 % at least one written NaN (43 % touched). These are
  projections from 238 episodes. robointer-droid takes the same picks through
  `repair_exteriors.py map` (95,186 of 95,378 episodes mapped).
- *Cost cut for the full run* (2026-11-17, `repair_exteriors.py run`). The first estimate was
  ~500 CPU-hours: `r4r check` (all checks, three cameras, 32 frames each) then a separate scan
  that decoded again and scored up to 40+ candidates on every pair. Profiled on 22 episodes, the
  check spent half its time drawing silhouettes (21 ms each, `fillPoly` of ~21k triangles, 85 %
  of them the Robotiq gripper) and a third decoding video. Now:
  - one pass per episode: the exteriors only, the 16 frames of the motion check's 8 pairs
    decoded once, the measured change kept for every candidate (`candidates.changes`);
  - silhouettes from meshes clustered on a 4 mm grid, triangles under 0.5 px² set as dots
    (`checks.scene.clustered`, `render.TINY`): 4.6 ms per silhouette, IoU 0.997 median (0.98
    min) against the full meshes. Only the dots apply to every `r4r check`, and only in
    pinhole views: clustering is set by the DROID run alone (`scene.CELL`). On AgiBot G2 it
    closed the head housing around the fisheyes (estimates 3.6 → 175-182 px, found by the cost
    lane; silhouette IoU 0.22-0.37 against the full mesh), and dots miss rim slivers in a
    fisheye (IoU 0.87). With the fix, G2's fisheye silhouettes are identical to the full mesh
    and its pinhole ones at IoU 0.985-0.995. That still moved the default checks (cost lane:
    G2 27406 head_back 4.5 → 131 px, G1 147012 head_left 90 → 121 px), from two changes: the
    dots in pinhole views, and the per-geom face subsample (the checks took full meshes and
    re-subsampled them with one shared random stream). Fixed (2026-11-17): the default draws the
    overlay's own subsample with no dots, exactly as before; `scene.CELL` and `render.TINY` are
    set only by DROID's run. On the cost lane's 8 G1/G2 episodes, `r4r check` with the
    pre-d5aa816 source and with the fix gives identical rows (176 of 176, every column; in
    `report-2026-11-17/lanes/render_regress/`), and a test compares the default silhouette with
    the old full render on a pinhole and a fisheye view;
  - candidates coarse to fine (`candidates.screen`): all on 3 pairs, the 6 best (coarse shift
    within 12 px first, then support) on all 8.
  Measured on the 248-episode sample at one thread: 0.41 CPU-s per episode whose exteriors pass,
  3.1 s per episode with a failing one, 1.6 s mean, i.e. ~43 CPU-hours for 95,658 episodes, plus
  ~0.3 s per episode for the fast-route reconstruction. Against the old scan, coarse to fine
  loses 1 of 109 replacements (41808 exterior 2, now NaN). Detection is unchanged: AUC 0.98 on
  the click-labelled cameras, 17 of 17 found, 2 of 21 false. Held-out clicks with the new picks
  (each click's jaw projected through the kept or chosen pose on the record shards): 6.7 px
  median (2.1 %, n 33; earlier 9 episodes 6.7, new 12 episodes 6.8), as before.
- *Full run* (2026-11-17 01:58-15:54, jpbl-s02-01, 8 single-thread workers; no Slurm): all
  192 blocks, 95,523 episodes screened, **45.0 CPU-h** (screen 44.2, fast-route
  reconstruction 0.7; 1.69 CPU-s per episode). Applied to `priors/droid/droid.episodes.parquet`
  (41,567 camera rows replaced, 17,653 NaN) and through the episode map to
  `robointer-droid.episodes.parquet` (41,553 / 17,636). Exterior cameras: 69.1 % kept,
  21.7 % replaced, 9.2 % NaN; episodes: 31.8 % with one replaced, 15.6 % with one NaN.
  **Coverage: both exteriors calibrated in 84.4 % of episodes (432 h of 512), at least one in
  97.1 % (497 h).**
- *Held-out clicks on the committed tables* (`r4r-cache/onboarding/franka-real/droid-ext/main_rescore/`):
  DROID 6.5 px (earlier 9 episodes, n 18) and 6.8 px (12 new, n 16; 4 clicks on NaN
  cameras), **6.7 px together (2.1 % of 320, n 34)**; robointer-droid on the same episodes
  through the map gives the same numbers. **RoboInter clicked directly** (10 fresh episodes, none
  used by DROID's sample or click sets, `verify/clicks/robointer-droid__robointer-droid.json`):
  **8.5 px median (2.7 %), p90 15.3, n 10**; one 47 px click (58184 exterior 2, a kept record
  the screen read at under 15 px); 9 of 10 at 1.5-11.7 px.
- *External references (validation only, nothing written into the priors;
  `droid-ext/compare_refs.py`).* DROID-3D (DepthWorld; gated, read with the user's existing
  access; reduced to `droid3d/droid3d_ext.parquet`) covers 71,006 episodes; PointWorld-DROID
  (NVIDIA research licence; `pointworld/pointworld_ext.parquet`) 33,190 of ours. Per camera
  against each (within 2 cm and 2°; within 5 cm and 5°; over 10 cm):

  | camera class | DROID-3D | PointWorld |
  |---|---|---|
  | records before the repair, all | 34 % / 62 % / 24 % | 33 % / 61 % / 24 % |
  | kept | 49 % / 89 % / 5.9 % (median 1.4 cm, 1.9°) | 47 % / 86 % / 6.7 % |
  | replaced: the old record | 0.3 % / 1.7 % / 68 % (15.7 cm, 17.9°) | 0.2 % / 1.3 % / 66 % |
  | replaced: our pick | 37 % / 78 % / 8.3 % (2.0 cm, 2.2°) | 33 % / 75 % / 9.2 % |
  | written NaN: the old record | 1.4 % / 7.0 % / 52 % (10.5 cm) | 0.9 % / 4.2 % / 56 % |
  | repaired table, all | 46 % / 86 % / 6.5 % | 44 % / 83 % / 7.3 % |

  Both independent references put the replaced and NaN records far off and our picks near
  theirs, so the classes line up with the large disagreements. The 2 cm / 2° share stays
  near 50 % even for kept records: the references disagree with each other and with DROID's
  records at that level (their own stated accuracy is ~5 mm / 0.4° for DROID-3D's ChArUco check).
- *NaN rescue from PointWorld (validation only).* Of the 17,599 NaN cameras, 4,075 (23 %)
  have a PointWorld pose; 3,581 of them pass the same motion gate (88 %, i.e. 20 % of all NaN
  cameras; 0.2 CPU-s each). Held-out clicks on 10 random rescued cameras (episodes 47282 91345
  6281 19973 65384 65091 95538 42406 81352 80206; 4 not clickable): **13.2 px median (4.1 %),
  n 6**, two at 30-32 px. Not at the bar on this small set; not adopted. The licence question
  is the user's.
- *Vertical-motion blind spot* (18496 exterior 1, 29119 exterior 1): not fixed. Tried:
  - the motion check on the gripper's bodies only: no separation (18496's wrong pick 4 px,
    its best candidate 13 px; 74644's right pick 48 px);
  - consistency with the record's shift: a candidate must move the drawn TCP by about the 2D
    shift the failing record asks for. On the click set it separates (18496: wrong pick 42 px
    apart, best candidate 16 px), but on the sample it vetoed 27 of 109 picks with support
    0.6-0.9 and shifts of 2-8 px, which look right. It is reported (`apart_px`), not used.
  In 29119 every candidate draws the gripper 24-28 px low: the right pose is not among the
  day's records. In 18496 the best candidate (5.7 px by the clicks) scores 13 px on motion with
  support 0.25. A support floor of 0.45 instead of 0.3 would turn 18496 into NaN but drops
  ~9 % of the sample's picks; not adopted on one example.

**Hours at ~15 px after the fix:** g2-cohort-02 (198 h, 8.3 px), flexiv's calibrated station
(~9 h, 11.6 px) and openneodata ur5e's station (~1 h, 10.3 px) join lane103 (62 h) and
g2-cohort-03 (6 h, 7.4 px): about 276 h. robomind ur5e-real is at the line (15.6 px).

## Per-episode top_head correction and state/video mismatch on AgiBot G1 / G2 (2026-11-16)

**`r4r correct`** (`src/r4r/checks/parts.py`) wires the DINO part check below into the pipeline as
a stage after `r4r reconstruct`. It applies a per-episode rotation of one moving camera:
- *Classifier.* A part classifier is trained once per dataset and camera on `--train` episodes
  of the shards (42 s for 35 G1 episodes) and cached as `parts-<camera>.pt` beside them.
- *Correction.* Each episode gets a rotation fit to its part offsets on 12 frames, with the
  translation held to 2 mm.
- *Gate.* The rotation is applied only if it is at most 6° and comes from at least 12 part
  offsets on at least 4 frames. It then moves the camera's pose column in the shard.
- *Record.* Every episode gets `corrections.<camera>` (degrees, parts, frames, applied or why
  not), which `r4r merge` copies into `meta/episodes` (`r4r/*` columns, `r4r/record`). Episodes already corrected are skipped.
- *Test.* `tests/test_check_parts.py` uses a synthetic scene with a 2° camera rotation and the
  true body labels as features. It checks that the rotation is undone, that the gate refuses
  large or thin corrections, and that the shard columns are rewritten.

**G1 cohort-04 top_head: holds on held-out clicks.** The classifier was trained on the 35
episodes of the earlier test, without clicks. It was applied to 30 new random episodes
(seed 20261116, none of them used before), where 33 jaw tips were clicked for validation on 23
episodes. The 8 earlier held-out episodes ran in production mode, with the classifier trained
on 35 episodes that include them (it never sees a click). Six of the new episodes are
flagged by sync (below) and reported apart.

| clicks (top_head jaw tips) | episodes | before: median / p90 / ≤ 15 px | after `r4r correct` | better / worse by > 5 px |
|---|---|---|---|---|
| new held-out, in sync | 17 (23 tips) | 13.5 / 31.9 / 65 % | 10.7 / 24.9 / 70 % | 7 / 1 (33786: 7 → 14) |
| earlier held-out | 8 | 15.6 / 23.8 / 38 % | 6.8 / 19.3 / 88 % | 6 / 0 |
| **all held-out, in sync** | **25 (31 tips)** | **14.0 / 29.5 / 58 %** | **9.9 / 25.4 / 74 %** | 13 / 1 |
| training tips (episodes of the classifier) | 27 (98 tips) | 15.6 / 35.8 / 47 % | 13.3 / 27.5 / 64 % | 10 / 1 |
| new held-out, sync-flagged | 6 (10 tips) | 54 median | unchanged | — |

- *Corrections.* In-sync rotations are 0.5–5.5° (median 2.5°). Three of 30 new episodes were
  over 6° and kept: 60483, 95669 and 141389.
  - With the gate opened to 12°, 95669 and 141389 improve (32 → 23, 52 → 31 px), and 60483 gets
    worse (11 → 38).
  - 60483 carries the large two-finger gripper described below. The gate stays at 6°.
- *What is left.* 95669 (32 px) and 141389 (52 px) are head errors larger than the gate. The
  hand cameras are untouched by this stage: the wrist views of the other arm are still at
  ~30 px ("G1 hand cameras").
- *Another gripper on some G1 units.* 5 of the 30 new episodes show a large two-finger gripper
  with a round black palm on one or both arms, not the OmniPicker: 30040, 53607, 54462, 54591
  and 60483. Four of them are sync-flagged. The description draws OmniPickers there, so the
  arm or gripper state may follow another convention. Not resolved.
- *Overlay read* (`r4r-cache/verify/g1-cohort-04_78640_correct.mp4`, held-out 78640, red recorded
  vs green corrected outline). At frames 120, 440, 760 and 860 the green outlines sit on both
  real grippers. The red ones are 5–10 px higher or to the side. The clicks there go from 15.1 to
  5.8 px.
- *Cost.* On a GH200 shared at 98 % with other jobs, 0.6–0.9 s wall per episode. That time is
  the decode of 12 frames and the body maps on the CPU. The DINO features themselves take
  about 4 ms of GPU per episode, so the 171k G1 episodes need ~0.2 GPU-h of model time and
  ~40 h of process time (0.8 s × 171k). Run as ~8 processes sharing one GPU, that is about
  5 GPU-h of occupancy, inside the ~12 GPU-h budget. On CPU only (DINO on 4 threads) it takes
  3.4 s per episode.
- Scripts and data (not in the repo): `/e/scratch/reformo/blanchon1/r4r-cache/verify/g1corr/`.
  - `mktop.py` and `zoom.py` make the sheets and zooms; `setclicks.py` holds the clicks, in
    `val_clicks.json`.
  - `score.py` scores before against after. `corr_job.sh` and `corr_g2.sh` are the GPU runs.
  - `*_before.parquet` are the shards before the correction.

**G2 cohort-01: the same correction does not help, and is not applied.** The classifier was
trained on 24 random episodes. It was validated on 34 episodes: 24 new random ones plus the 10
of the earlier click set, with 8 new top_head tips clicked on 8 in-sync episodes.
- In-sync top_head goes 15.4 → 16.3 px (n 14, 13 episodes): 1 episode better and 1 worse by
  more than 5 px. The proposed rotations are mostly under 1.5°.
- After the sync flag, the remaining G2 error is not a head rotation. The largest in-sync
  errors are 1696 (cart, 60 px, ρ 0.43, not flagged), 5166 (37) and 1188 (34).
- All held-out clicks of in-sync episodes (old set without 10102 and 26517, plus the new tips):
  **17.7 px median (n 23, 21 episodes)**, top_head 15.4 (n 14). It still fails narrowly. The old
  set alone, in sync: 25.4 px (n 15), mostly hands and fisheyes of the cart episode 1696.
- Overlay read: `r4r-cache/verify/g2-cohort-01_25366_correct.mp4` (held-out 25366, a supermarket
  scene with a cart). At frames 80, 240, 400 and 560 the recorded and corrected outlines nearly
  coincide (rotation 0.7°). Both follow the real arms, and the left gripper outline sits on
  the gripper holding the cart handle. The right jaw tip clicks at 22 px before and 20 px after.

**State/video mismatch: no lag or time-scale fix, shipped flagged.** `g1corr/syncfix.py`
correlates the hand-camera image motion with that arm's joint speed. For each flagged
episode it scans three fixes:
- the episode's own state with offsets of ±10 s and time scales of 0.5–2;
- the states of the 6 episodes before and after it (±2 s, scale 0.9–1.1);
- for 169413, a fine scale scan of 0.4–1.6 per arm (`syncscale.py`).

| episodes | plain ρ | best over the scan | in-sync controls |
|---|---|---|---|
| G1 96635, 23969, 28325, 46303, 88082, 169413 | −0.32 … −0.04 | 0.10–0.34 at scan edges; 169413 0.75 at scale 0.64 for the right arm but 0.67 at 0.92 for the left (no common fix) | 57991, 54948: 0.69 at scale 1, offset 0 |
| G2 10102, 26517, 1696 | −0.03 … +0.02 | 0.35–0.47, no better than neighbouring episodes (0.33–0.56) | 5166 0.90, 0 0.66 (9000 −0.08: the hand-camera test is weak on G2) |

No single lag, scale or neighbour's state brings any flagged episode near the in-sync 0.6–0.9.
They stay flagged: `r4r check` writes `sync_flagged`, and `r4r merge` copies it into
`meta/episodes` (`r4r/*` columns, `r4r/record`) (`checks.sync_flagged`).

| dataset | random sample | flagged episodes | share of frames (hours) |
|---|---|---|---|
| g1-cohort-04 | 30 (new) | 6 (20 %): 54462, 54591, 30040, 53607, 42850, 120930 | 31 % |
| g1-cohort-04 | 44 (arm-kinematics set) | 4 (9 %) | — |
| g2-cohort-01 | 24 (new) | 7 (29 %): 17315, 10471, 14, 24998, 7381, 28866, 12968 | 28 % |

- G1: the flagged episodes are mostly bad. Their 10 tips have a median of 54 px (6–210),
  against 13.5 px in sync. Still, 4 tips (in 54462, 54591, 42850 and 53607) are within 16 px.
- G2: the flag over-calls. 7381 is flagged (ρ −0.02), but its two top_head tips click at 5 and
  9 px; the G2 head check has AUC ~0.7 (below). The cart episodes 10102 and 26517 are truly off
  (hand 101 px, top 117 px).
- The samples are small: the flagged share is roughly 10–30 % of G1 hours and up to ~30 % of G2
  hours, and the G2 share includes false flags.

**Re-check on visible fingertips only (2026-11-17).** Every validation click was looked at again on
a crop around it. A click counts only where a jaw tip is visible. Results: G1 holds, and G2 passes
without the correction. Scripts are in `r4r-cache/verify/g1corr/` and `g1corr/sync2/`:
`markcheck.py` draws a candidate click on a crop, and `setclicks.py` holds the new G2 clicks.
- *Click fixes.*
  - G1 (`val_clicks_v2.json`): three clicks were beside the jaws on empty background and were
    re-clicked: 139228 right, 60483 left and 136192 right. 130441 right was dropped because its
    tips are under the cloth.
  - G2 (`g2old_clicks_v2.json`, `g2val_clicks_v2.json`): 21878 hand_right was on a separate
    object on the floor, and in 5166 top_head the tips are hidden under the held paper. Both were
    dropped.
  - Old values are kept as `click_old`.
- *New G2 clicks.* A fresh random sample of 60 cohort-01 episodes (seed 20261117, none used
  before) gave 20 top_head jaw tips on 20 in-sync episodes. Hidden, ambiguous and blurred tips
  were skipped; some frames carry a blur patch over the gripper. Two caveats:
  - Each click started from a crop centred on the drawn tips, then moved onto the real tip, so
    some anchoring is possible.
  - Only frames with a clearly visible tip were kept.

Results on in-sync held-out clicks (median px, n):

| dataset | clicks | as reconstructed | with `r4r correct` |
|---|---|---|---|
| g1-cohort-04 | all cameras, 49 on 25 episodes | 15.2 | **13.2** (≤ 15 px: 61 %) |
| g1-cohort-04 | top_head, 30 | 13.8 | **9.6** (80 %) |
| g1-cohort-04 | hands, 12 / fisheyes, 7 | 30.5 / 14.0 | unchanged |
| g2-cohort-01 | all cameras, 41 on 33 episodes | **10.4** (68 %) | 11.2 |
| g2-cohort-01 | top_head, 33 (new 20 alone: 6.2 → 7.3) | **8.7** | 9.9 |
| g2-cohort-01 | hands, 3 / fisheyes, 5 | 27.5 / 15.1–40 | unchanged |

- *G1.* `r4r correct` stays the per-episode stage for top_head. The hand views of the other arm
  (hand_right 33.9 px) are the remaining weak camera, and only the overall median passes.
- *G2.* The correction is not applied: it costs ~1 px on top_head. Pooled over the 32 corrected
  episodes, the mean rotation is (−0.05, −0.36, +0.12)° ± 0.2° about the camera x, y, z axes, so a
  dataset-level G2 head rotation would remove nothing either.
  - G1's corrections share a pitch of about +1.3° (x axis, both sets) on top of the per-episode
    spread.
  - G2's hand and fisheye clicks are few (8). The earlier misses there (cart episode 1696:
    60-69 px) remain.
- *Sync flag on G2 over-calls.* The fresh 60 episodes plus the earlier 34 (94 episodes) flag 29
  (31 %), 29 % of their frames. On 8 flagged episodes, the drawn tips at the click target frame
  were looked at:
  - on the real gripper (≤ ~15 px): 1892, 2595, 4095, 4988 and 7905;
  - far off: 8612 (drawn on the empty floor) and 9565 (no gripper where drawn);
  - unreadable: 7407.

  **Corrected 2026-11-17 (later):** this one-frame read was misleading. Three of the five
  episodes "on the real gripper" here (2595, 4095, 4988) are far off at their second target
  frame. With two frames read, about 64 % of G2 flags are real, which puts ~18 % of G2 hours
  off ("G2 sync flag: AUC" below).
- *Sync share on G1.* A fresh random sample of 100 episodes (seed 20261117) flags 21 (21 %), 24 %
  of their frames. Pooled with the 30 above, 27 of 130 episodes are flagged (26 % of frames). On
  G1 the flag is mostly right: the 10 tips of flagged episodes above are at 54 px median, and 4 of
  10 are within 16 px. That puts about 15 % of G1 hours truly off. The flag ships as is; no lag or
  scale fix exists (above). Logs: `g1corr/sync2/g1a.log`, `g1b.log` (`r4r check`) and `tail.log`
  (`synconly.py`, the same sync test without the camera estimates).
- *Overlay videos, read again.*
  - `verify/g1-cohort-04_78640_correct.mp4`: in video frames 60 and 215, the green corrected
    outlines sit on both real grippers, a few px closer than the red ones.
  - `verify/g2-cohort-01_25366_correct.mp4`: in frames 40 and 280, the outlines nearly coincide
    and follow both real arms and grippers.
- *Hours at ~15 px (overall median).* g2-cohort-01 (516 h, ~420 h without the truly-off share)
  passes as reconstructed. g1-cohort-04 (2,620 h, ~2,200 h in sync) passes once `r4r correct
  --camera top_head` has run over the whole dataset, which has not been done yet (~5 GPU-h
  occupancy, above). Its wrist views of the other arm stay at ~30 px.

**OpenNeoData per-setup third views (2026-11-16, openneo3).** Held-out clicks on setups placed
without clicks, one or two fingertips per setup (`/e/scratch/reformo/blanchon1/r4r-cache/onboarding/openneo3/`):

| dataset | method | setups | n | median px | verdict |
|---|---|---|---|---|---|
| arx5 | gripper shift test (light third views) | 6 | 7 | best shift +1 cm (24.1 → 24.0) | gripper right, no change |
| arx5 | light route with ARROW focals held (272-437 px) | 8 | 5 | 24.1 → 32.3 | worse, reverted |
| arx5 | `r4r station --seeds 4 --focal-std 0` (passed fit check) | 10 | 19 | 20.8 (first 3 setups 10.1, next 7 21.5) | fail, not written |
| arx5 | same setups, wrist views of the other arm | 5 | 5 | 42.1 | fail |
| ur5e | `r4r picks` + picks-only solve, focal 362 held (accepted by residual) | 7 | 9 | 35.2 | fail, not written |
| ur5e | same, focal free (354-608 px) | 3 | 6 | 30.5 | fail |
| ur5e | same, auto-19980 | 1 | 8 | 21.2 (TCP +2 cm → 11.2) | fail |

The fit check (epipolar < 4 px) and the pick residuals (2-4 px) do not predict the held-out
error. ur5e's transferred picks sit on the base and shoulder, far from the gripper; arx5's
`r4r station` passes depend on the seed. No hours added: arx5, arx5-single and ur5e ship
wrists (arx5, arx5-single), end effectors and state on every episode, the third view NaN
outside ur5e's stack-cups-reversely-A.

**Silhouettes on OpenNeoData (2026-11-17, openneo3 takeover).** `r4r silhouette` with SAM 3
masks, same held-out clicks (`priors/onboarding/arx__x5.md`, `ur__ur5e.md`, sections 2026-11-17):

| dataset | setups | passing (IoU >= 0.5) | clicks on passing setups | all clicks | verdict |
|---|---|---|---|---|---|
| arx5, focal free | 18 | 13 | 16.2 px (n 19, p90 27) | 16.4 px (n 24) | at the line, not written |
| arx5, focal 500 held | 18 | 13 | 19.3 px (n 19) | 17.2 px (n 24) | not written |
| ur5e, from picks seeds, focal 362 | 8 | 0 (IoU 0.27-0.48) | — | 42.9 px (n 9), 40.6 px (n 6) | fail: real gripper unlike the drawn one |

No hours added: arx5 third view NaN outside its 8 rig setups (24 px), ur5e outside
stack-cups-reversely-A, arx5-single everywhere.

**G1 wrist views of the other arm (2026-11-17, night): the error is per episode; no fix.**
Scripts are in `r4r-cache/verify/g1corr/hand/`. `g1_other.py` fits a model on calibration clicks
and scores held-out clicks. `mkhand.py` and `setclicks.py` hold the new held-out targets.
- *Clicks.*
  - Held-out: the 12 other-arm wrist clicks above plus 21 new ones on 16 val episodes (`val_hand.json`),
    visible tips only and never fitted. That is 33 clicks on 24 in-sync episodes.
  - Calibration: the 28 other-arm tips of the hand-mount fit, on 11 episodes, re-reconstructed
    with current priors.
  - Own jaws: 5.0 px median (n 42).
- *Model.* Each wrist camera is held at its reconstructed pose relative to its own TCP, and the
  other arm's jaw tips are drawn through the description.

| model fitted on calibration other-arm clicks | calibration | held-out (hand_left / hand_right) |
|---|---|---|
| none (current priors) | 10.7 | **20.3** (14.5 / 25.6) |
| right arm root, 6 DoF | 9.8 | 22.4 |
| left root, or both roots | 9.8 | 22.4 |
| joint offsets 2/4/6 per arm (+1.5/+3.4/+1.1°, −0.4/−2.8/−1.0°) | 10.2 | 21.6 |
| joint offsets 1-7 per arm | 9.4 | 22.2 |
| hand mounts refitted on own jaws only (< 0.4°, < 4 mm) | 11.1 | 20.7 |
| hand mounts refitted on own and other-arm clicks | 9.7 | 21.3 |
| TCP length of the arm seen (−7 mm) | 11.0 | 20.6 |
| state lag −15 / −8 / −4 / +4 / +8 / +15 frames | — | 22.9 / 25.0 / 22.6 / 20.4 / 24.9 / 28.5 |

- *Not per unit.* The top_head records come in 136 calibration families, and 78 of them (≥ 500
  episodes each) cover 94 % of episodes. Within one family the errors disagree:
  - family 0 (11,783 episodes): calibration episodes 0 and 2 at 7-18 px, held-out 119164 at
    26 / 72 px;
  - family 2: 20000 at 6-9 px, 158531 at 46-48 px.

  A per-setup fit (`r4r mount` by family) has nothing consistent to fit.
- *Not the mount.* A wrist-camera rotation moves the own jaws by the same pixels as the other arm,
  and a translation moves the near own jaws more. Refitting the mounts on own jaws only leaves
  them where they are. The camera is right relative to its own gripper; `r4r mount` fits a camera
  rotation and cannot help here.
- *Not the description at the dataset level.* Arm roots, joint offsets and TCP length all
  improve the calibration clicks and make the held-out ones worse. The calibration clicks look
  better (10.7 px) only because the mounts were fitted on them.
- *Cause.* The seen arm is displaced 1-3.5 cm relative to the camera's arm, differently in each
  episode. In the torso frame, hand_left mostly shows −x and hand_right mostly +y, with no common
  vector. The top_head error was per episode too, before `r4r correct`. Arm calibration per
  session or measured-state errors under load are possible; nothing here separates them.
- *Per-episode DINO offset (prototype, not adopted).* `g1_dino_other.py` follows `r4r correct`:
  - Per wrist camera, it trains a part classifier on the 35 training episodes (no clicks).
  - Per episode and wrist camera, it measures the other arm's part offsets and solves a 3D
    translation of that arm in the episode frame, with a 3 cm prior and a 6 cm gate. The camera
    and the own arm are held.
  - The estimates are 1-5 cm on 50-130 part offsets per view (12 frames). In several episodes
    the two views give opposite lateral (y) components, as an inter-arm offset would.

  Held-out other-arm clicks (n 33), median px:

  | variant | all | hand_left | hand_right | better / worse by > 5 px |
  |---|---|---|---|---|
  | none | 20.3 | 14.5 | 25.6 | — |
  | per view, 12 frames | 18.6 | **10.8** | 25.0 | 9 / 7 |
  | per view, 36 frames | 18.2 | 12.1 | 26.0 | 10 / 6 |
  | per view, gripper + links 5-7 only | 18.4 | 16.0 | 25.5 | 10 / 8 |
  | one relative offset from both views | 24.2 | 12.6 | 28.0 | 8 / 4 |
  | its y component only | 17.6 | 13.9 | 29.9 | 5 / 5 |

  - hand_left gains in every per-view variant: the right arm, seen from the left wrist, does
    carry a per-episode offset that DINO partly finds.
  - hand_right never gains. There the left arm is small, blurred or at the image edge, and the
    own jaws dominate the frame.
  - With 6-8 clicks worse by more than 5 px, it is not reliable enough to write. It is not in
    the pipeline. The output would also need a place for a per-episode arm offset, e.g.
    per-episode `kinematics` in the side file.
  - Cost: ~25 s per episode on CPU (12 frames, both wrist views), classifiers ~7 min each.

**G2 sync flag: AUC (2026-11-17, night).** The check is
`r4r-cache/verify/g1corr/sync2/sync_auc.py`. The labels cover 55 episodes, 15 of them off:
- 22 flagged episodes, judged on the drawn gripper at their two top_head target frames: off when
  either frame is more than ~30 px off. A one-frame read missed 4 of the 14 off episodes.
- 33 clicked in-sync episodes: off when the median click error is over 30 px (1696 only).

| score (low = off) | AUC, all 55 | AUC within the 22 flagged | flagged at < 0.35: off / ok |
|---|---|---|---|
| mean ρ over cameras (the shipped flag) | 0.94 | 0.79 | 14 / 8 |
| mean ρ, threshold 0.15 instead | — | — | 12 / 2 |
| min over cameras | 0.93 | 0.80 | 15 / 23 |
| hands mean | 0.94 | 0.74 | 13 / 4 |
| head cameras mean | 0.92 | 0.70 | 13 / 7 |
| top_head alone | 0.86 | 0.63 | 13 / 11 |

- The overall AUC is inflated: the clicked negatives were chosen in sync.
- The shipped flag is right ~64 % of the time on G2. No single camera or other aggregate
  separates better within the flagged episodes.
- A stricter G2 threshold of mean ρ < 0.15 keeps 12 of 15 off episodes and drops 6 of 8 false
  flags (precision 86 %). The threshold is not changed in code, since G1 has no labels at 0.15.
  `sync_rho` is in `meta/episodes` (`r4r/*` columns, `r4r/record`) (`checks.sync_rho`) for users to threshold per dataset.
- Share of G2 hours off: ~64 % of the 29 % flagged, so ~18 %. The labels are thin (22 flagged
  episodes).

**Round 2 (2026-11-17, openneo3).** arx5 with the third-view focal held at 491 px (no recorded
intrinsics; the tightest rig and a D435-class stream) and the right arm base refit per setup
(`r4r silhouette --free-body right_base_link`), written only where the fit check passes and a
second fit on disjoint episodes agrees (`--second-sample`, <= 8 px over the workspace):

| dataset | setups written | episodes (h) | held-out clicks on them | fresh clicks, unused setups | other arm in wrist views |
|---|---|---|---|---|---|
| arx5 | 16 | 3,554 (~73 h) | 9.6 px (n 15) | 17.7 px (n 5; tips mostly hidden in this view) | 37.9 px (n 7): not fixed |
| ur5e | 0 | — | `--exclude gripper` 34.4 / 23.7 px; adapter + housing, gripper 10 cm out: 32-43 px | — | — |

arx5's third view is ready on those 16 setups (a thin fresh check); its wrist views' other arm
is not. ur5e stays at stack-cups-reversely-A (~1 h).

**Rounds 3-4 (2026-11-17).** arx5 under main's scatter gate (<= 3 cm) with mirrored starts and
two-sample agreement, written setups held (fast route): 16 setups (2,860 episodes, ~59 h);
held-out clicks on the 8 kept from round 2: 9.1 px (n 15); fresh facing-frame clicks on unused
episodes: 12.2 px (n 10, round-3 setups), 10.0 px (n 12, round-4 setups). 8 round-2 setups
removed (scatter 3.2-10.9 cm).

**Round 5 (2026-11-17).** Per-episode scatter in pixels and with the setup's right base held:
no scatter form predicts arx5's clicks (AUC 0.44-0.49 on 32 clicked setups); fits with IoU >=
0.5 sit at ~9 px whatever cut is added. Gate chosen on the second sample's agreement (4.2 px
pixel scatter + agreement <= 8 px): 25 more setups, fresh facing clicks 7.9 px (n 14). arx5 third
view: 41 setups, ~124 h.

**YAM wrist mounts and station rigs (abc-130k, molmoact2-yam; 2026-11-16, evening).** Re-scored
with `redraw` on the same clicks, plus a second held-out wrist set per abc dataset (other-arm
fingertips in wrist views of 24 (848) / 20 (640) new random episodes, none used by a rig;
`/e/scratch/reformo/blanchon1/r4r-cache/onboarding/yam/w3/own/ho848.json`, `ho640.json`).

Findings:
- *Station rigs were not reaching reconstruct.* The light route runs with the priors only:
  abc-848 had no station blocks except 1 and 6, and the rigs' fitted joint offsets (wrist
  joints 2-5 deg) were reverted from the dataset level because they are per station. Priors
  stations can now hold `kinematics` (`offsets`, `time_offset`) and `r4r rig --write` writes
  there. With every abc-848 station rigged and written (0-15), the top view went 14.1 → 11.0 px.
- *Own fingertips do not pin a D405 wrist mount.* The jaw tips lie at one depth (~13 cm), so a
  rotation of the camera and a shift of ~2 cm give the same tips: a rotation fitted to the tips
  alone (residual 6-9 px) made the other arm worse (46 → 50 px). A wrist-only rig (top camera
  ignored, no free body: hand-eye of the moving camera in a static scene) pins the rotation but
  not the translation (it moved the camera 2-5 cm and drew the jaws far too large). Taken
  together, hand-eye rotation + tip translation, the 848 wrists improved.
- *The other arm stays ~28 px off in the wrist views.* Per-episode right base (light route,
  3 cm / 4 deg) and per-episode wrist mounts (1.5 cm / 5 deg) change it by ±3 px; the errors
  point in different directions per episode. Own-tip clicks also move by ±8 px between
  episodes of one station (cameras re-seated). Click noise on the other arm's fingertip in
  oblique wrist views is ~10 px.
- *Description check (fingertip length, gripper roll).* The top-view clicks' best TCP shift is
  0 to +3 cm (no length change); the gripper roll (joint 6 zero) is now applied per station from
  the rigs; the open jaws in the 848 wrist views are ~7 % narrower than drawn (opening or
  camera distance, not separable from the tips). No description change.

| dataset | set | before (median px: all / top / wrist) | after | change |
|---|---|---|---|---|
| abc-848x480 | original 19 clicks | 17.0 / 14.1 / 46.5 | 13.4 / 11.0 / 35.7 | hand-eye/tip wrist mounts (dataset level), 16 station rigs written (focals, right base, joint and time offsets) |
| abc-848x480 | + 12 new wrist clicks (31) | 23.9 / 14.1 / 39.9 | 20.2 / 11.0 / 28.2 | same |
| abc-640x480 | original 21 clicks (re-run base: 20.4 / 16.6 / 27.1) | 17.4 / 16.4 / 26.9 (as published) | 17.4 / 16.6 / 20.2 | 14 fx~313 / OAK stations rigged and written (1 14 15 16 17 24 26-29 36-39), incl. searched wrist mounts of OAK stations 15 16 28; the D405 stations' rigs were still running (see below) |
| abc-640x480 | 7 new wrist clicks | 30.7 (wrist) | 35.7 | same; per click st 27 99 → 37, st 36 19 → 52, the rest unchanged |
| molmoact2-yam | original 10 clicks | 35.6 / 25.2 / 114 | unchanged (35.6) | hand-eye mounts with a free focal (384 / 422 px vs the inferred 262.8) fit the own tips (3 px) but put the other arm 215 px off: not written. Second pass: no camera model or intrinsics upstream (README, info.json, paper); the D405's 16:9 full-field modes give ~270 px at 512, but the wrist view is ABC's D405 view magnified ~1.6× (a crop). Rigs with the wrist focal held at 420 / 348 (top free → 474 / 462 px): 40.5 / 40.5 px, not written |

Verdict: abc-848 passes the overall median on its original clicks (13.4 px) and its top camera
holds (11.0 px, 723 h of top views), but its wrists (28 px over 19 clicks) and the pooled set
(20.2 px over 31) do not. abc-640 and molmoact2 still fail. No YAM dataset is ready by the bar
of a median ~15 px in every camera. Videos of held-out episodes (jaw points from the twin's
columns): `yam/w3/vid/abc848_6537.mp4`, `abc640_48467.mp4`, `molmo_775.mp4`.

**Follow-up (2026-11-17, night).** All 42 abc-640 station rigs finished. Written with gates from
the rigs' own two episode groups (a joint offset only where the groups agree within 1.5°, a
new right base only within 3 cm / 3°, the earlier 20-episode right bases kept): original clicks
17.4 → 17.7 px (top 16.6 → 17.5, wrists 20.2), 7 extra wrist clicks 35.7 → 33.3, all 28
together 20.3 → 19.5. Station 9 (OAK, 52 h, wrist mounts previously unset) top 51 → 13 px;
other stations move both ways (2 better, 19 and 30 wrists worse) within click noise. Merging
the rigs ungated gave 19.4 px, dropping their joint offsets 16.3 px: no merge reaches 15.
Pooled DINO offsets of the other gripper (the HSR / `r4r mount` signal) were measured in the
abc-848 wrist views of 195 episodes: per episode 28.2 → 28.5 px on the 19 clicked wrist
targets, per station 28.2 → 31.4; the shifts do not follow the click errors, and the drawn
outlines in the click frames sit on the real gripper within ~10-20 px. The wrist errors are at
fingertip level with the other gripper 0.25-0.4 m away (1 cm ≈ 10 px). Not written. molmoact2:
right base y swept 0-0.30 m: the written 0.197 m holds (top 25 px), the two wrist clicks stay
~100 px off in every variant. Details: `priors/onboarding/i2rt__yam.md` (2026-11-17, night).

**Gripper model (2026-11-17, early morning).** The ABC D405 setups carry i2rt's crank_4310
gripper, not the delivered linear fingers (i2rt `robot_models/station/yam_station_crank_4310_d405`):
its TCP is 4.5 cm off the flange axis and its claws travel 0.0396 m per finger. Checked per setup by
drawing the CAD jaws (CAD mount and fingers, recorded opening) on the wrist frames: crank on 26
abc-640 setups and 14 abc-848 setups, linear on the rest and on molmoact2. Written as `ee` and
finger travel (station overrides where the setup differs). Held-out clicks, with main's held top
poses: abc-848 all 31 clicks 21.0 → 15.4 px (wrists 28.2 → 18.7, top 11.2 → 13.8); abc-640 all 28
18.2 → 19.4 (top 13.8 → 12.1, original wrist clicks 20.2 → 41.9, extra wrist clicks 33.3 → 19.4).
The CAD wrist mounts fit the own jaws but are not written for ABC: the station fits were made
around the old mounts, and swapping the mounts alone worsened abc-640's wrists; a re-rig with the
CAD mounts held is next. molmoact2: linear gripper, CAD linear mount, wrist focal 242.6 px from 10
one-time own-tip clicks, then a rig with those held (top focal 387.6 px, right base, joint offsets):
35.6 → 17.9 px (n 10). abc-848 was then re-rigged (15 of 16 stations) with the CAD crank wrist
mounts, gripper and right base (0.61 m) held: the rigs agree with themselves better than the
old-model rigs (residual 1.10 → 0.87 px, right-base group disagreement 2.1 → 0.6 cm, joint-offset
group difference 0.62° → 0.39°) and the held-out clicks go 21.0 → 17.0 px over all 31 (top 11.2 →
10.7, wrists 28.2 → 21.1); written. abc-640 keeps the gripper model on its old mounts until the
same re-rig. None of the three is at ~15 px in every camera.

**abc-640 re-rig and click audit (2026-11-17, morning).** The click sets were audited for
visible tips (raw crops around each click, nothing drawn): 6 of 31 abc-848 and 8 of 28 abc-640
clicks are on hidden or indiscernible tips (inside or behind held objects, motion blur, no
gripper at the click); list in `priors/onboarding/i2rt__yam.md`. abc-640 was re-rigged under the
CAD model (gripper type per station, CAD D405 mounts, CAD right base; 44 of 45 stations): rig
residual 1.35 → 1.19 px and right-base group disagreement 2.55 → 1.45 cm against the night rigs.
Held-out, visible tips: abc-640 19.7 → 13.2 px (n 20; top 12.1, wrists 17.8); all 28 clicks 18.2 →
17.9. abc-848 (all 16 stations now re-rigged): visible tips 17.0 px (n 25; top 10.7, wrists 19.8).

**YAM other arm in the wrist views (2026-11-17, late morning).** The residual is ~1.7-1.9 cm at
the seen gripper (17.8 / 19.8 px at 0.25-0.33 m) with no dependence on depth, reach or height;
it varies within a station and the per-episode light solves move the right base 0.1-2.5 cm, so it
is per episode, as on AgiBot G1 but smaller. A per-episode right base (free, offline-gated, or
gated in the library on even/odd bursts) does not improve both abc datasets on all clicks and
its gains change with the burst count (abc-848 visible 17.0 → 11.9 with 6 bursts, 17.0 with
12): not written. molmoact2's per-episode top camera gained from twice the bursts
(`light_bursts: 12`: 17.9 → 12.0 px on its 10 clicks), but not on a fresh set (13 visible-tip
clicks on 15 unused episodes: 19.0 px with 12 bursts vs 16.6 with 6): reverted, 6 bursts kept.

**YAM pooled DINO wrist mounts under the CAD gripper (2026-11-17, afternoon).** `r4r mount` per
station on both wrists (the other arm's gripper and claws, crank stations drawn with the i2rt
crank_4310 meshes) passes its 1° even/odd gate on about half to two thirds of the stations, with
rotations mostly 0.2-1.5°. abc-848 visible held-out wrists 19.8 → 14.8 px but fresh `--facing`
wrist clicks 10.7 → 11.6 (n 15); abc-640 unchanged (held-out 17.8, fresh 13.7; n 9 each). Not
written, not applied to molmoact2. Details in `priors/onboarding/i2rt__yam.md`.

**YAM all-camera fresh click sets (2026-11-17, late afternoon).** Pre-registered rule: fresh random
set, all-camera median ≤ 15 px with n ≥ 15. abc-848 10.7 px (n 25; held-out visible 17.0) passes.
abc-640 12.3 px (n 15; held-out 13.2) passes. molmoact2 15.7 px (n 21; held-out 17.9) fails by 0.7 px,
with a 90% bootstrap interval of 12.6-23.4. Nothing was fitted on these clicks. The fresh sets are
the honest estimate: random episodes never used for a choice. Their bias is towards clickable,
facing frames.

**YAM evening (2026-11-17).** With 9 more fresh top clicks, abc-640 is at 11.1 px (n 24; 90%
bootstrap 9.3-14.8) and passes. molmoact2's top camera is pinned per placement: `r4r stations`
finds 807 runs, with sub-pixel background shifts within a run. The per-episode light solves
within a run scatter 3.9 cm / 3.4° (median). The right base is already held. Holding each run's
top camera at the median of 5 sibling solves gives 15.1 px vs 18.2 px per episode on a separate
fresh set (n 13). Not written: n is under 15 and 5 siblings is too few.

**YAM molmoact2 held-per-run (2026-11-17, night).** Tested on 50 runs with up to 10-15 sibling
light solves each and a robust inlier average. The gate holds 8 runs (strict) or 25 runs (loose).
On a new fresh set (20 top-camera clicks in held runs, seed 2034) the result is: per-episode
14.5 px, held 15.5 / 15.7 px. The mean falls from 17.5 to 14.8 px and the max from 60 to 24 px,
but the median does not improve, so it was not written. Projected cost: 30 CPU-h to hold all 807
runs, against 127 CPU-h for per-episode light solves. Light solves pinned to 4 cores take 13 s per
episode, against 37 s unpinned. `limit_threads` now caps OpenCV at the user's thread count.

**YAM molmoact2 top camera per run from silhouettes (2026-11-18).** The per-episode light solve
trades a sideways shift against a rotation (3.1 cm median, r = -0.91 with yaw), 11.6 px median on
the drawn workspace. One `r4r silhouette` camera per `r4r stations` run (SAM 3 masks, 22 runs,
IoU 0.55-0.74, refits within 3.4-6.8 px) gives **6.0 px** on 15 fresh blind-read checked top-camera
jaw-tip clicks against 17.3 px per episode (90% 4.7-8.3 vs 14.7-23.7). Written for the 22 runs
(run-keyed stations, episodes table). Earlier YAM jaw clicks were placed between the jaws while
the `jaws` metric scores the nearer tip: those medians are upper bounds.

### Held-out push (2026-11-17)
Scripts are in `/e/scratch/reformo/blanchon1/r4r-cache/verify/push/code/`. Fresh click sets are
`verify/clicks/<family>__<dataset>.fresh-2026-11-17.json`. They cover random episodes never used by
a rig, fit or click set, clicked blind on gridded crops with nothing drawn.

| dataset | h | before | after | what changed |
|---|---|---|---|---|
| galaxea-open-world r1-lite | 484 | 20.5 px, n 11 | **13.7 px, n 34** (p90 34); 16.1 if 3 hidden-tip clicks are kept | No priors change. One wrist click was on the gripper body (re-clicked). Three head clicks were on the gripper housing while the tips were behind a laptop lid or in a curtain, as the arm's own wrist view of that frame shows (skipped). 12 fresh episodes gave 13.9 px over 25; 9 visible-tip clicks on 42 more episodes (12.9 px, 63 of 72 targets not clickable) settle it at 13.7 px. |
| robomind ur5e-real | 36 | 15.6 px, n 11 | **14.4 px, n 12** (p90 28.5); 15.6 if 6 hidden-tip clicks are kept | No priors change. The 67 px click (4846) is not a wrong session camera: the preview draws the arm and gripper on the real ones, and the tips grip the flower bunch (the click was on a knuckle). 6 of 11 verify clicks had the tips in a held object or under the gripper body (skipped); 7 clicks on 18 fresh moving episodes (15.6 px). Best TCP shift +3 cm (12.3 px), not written. |
| realsource-world | 341 | 14.8 px, n 15 (p90 120) | **14.0 px, n 27** (p90 51; scene 14.4) | The two 181-218 px "wrong hand records" were misclicks. 1,819 per-episode records are > 5 cm / 20° from their camera's median and were replaced by their station's good records. The right arm base is placed per station from the upstream head hand-eye to both arm bases (1-5° off the description). 10 fresh episodes were added (21.7 → 14.7 px on them). |
| xvla-soft-fold | 26 | 22.1 px, n 13 | **11.7 px, n 17** (p90 29.5; cam_high 13.7, n 14) | 5 old clicks had the tips buried in the cloth they pinch (skipped: 14.3 px on the 8 left); 9 fresh clicks; pooled 17.5 px. No upstream calibration exists (HF card: a raised cam_high mount only). The recorded `eef_quaternion` is 10.2 mm off FK of link6 on both arms; j2 +2.04°, j3 −2.04° bring it to 0.1 mm (Piper firmware S-V1.6-3 joint-zero convention). Written as `kinematics.offsets`: 17.5 → 11.7 px. |
| robocoin Kuavo lane01 / lane100 | 273 | 19.7 / 15.7 px (visible tips, n 22 / 13) | **18.7 / 13.7 px** on 19 held-out episodes with their own offsets | New per-episode columns in the episodes table: `offset.<joint>` (joint offsets added to `kinematics.offsets`) and `root.<body>` (a free body's pose per episode, for G1). Per episode, joints 1-2 of both arms (head fixed) fitted to that episode's pooled DINO forearm/hand maps, applied when its even and odd frames agree within 2° (19 of 27). lane100 passes, lane01 does not (its worst clicks 53-83 px are not moved). ~3 CPU-min + 0.5 GPU-s per episode; not run on the other 25,500 standing episodes. Earlier (lane / half fits): no gain. |
| robocoin lane104 | 55 | 40.4 px, n 68 (16.2 on the first 10) | 22.9 px, n 67; 22.7 after the remaining setups and the Piper joint zeros | The head camera differs per setup (the 16 vs 44 px gap is real: centre-of-image and spread-out frames). 75 setups from `r4r stations` (small runs folded into their repo), 53 fitted by `r4r silhouette` with the shared fit bias (−6.2, −1.0, +3.5)° removed, no clicks in the fits; 22 setups still on the dataset camera. Not at the bar. Details: `priors/onboarding/agilex__cobot_magic.md`, "lane104 per-setup head cameras". |
| HABIT | 164 | partial | not scored | Of 10 fresh episodes, the front_view targets mostly show the person and no gripper (handover tasks). Not clicked. |

How the records were checked (`rsfix.py`): records within a station spread 1-4 cm / 1-12°. Two
blocks fall outside: right_hand_camera of unit `344522300755-…` (1,706 episodes, 14 cm; the own
jaws drawn ~65 px beside the real ones) and the head of unit `408222301835-…` (113 episodes, 47°).
The same check applies to any dataset whose per-episode records come in families.

**Hours at ~15 px:** galaxea-open-world (484 h) and realsource-world (341 h) join the 276 h
above: about 1,100 h. Later on 2026-11-17: robomind ur5e-real (36 h; only its moving episodes in
held sessions are usable) and xvla-soft-fold (26 h). Kuavo lane100 holds only on the 19 episodes
with their own offsets; lane104 does not hold.

**Kuavo per-episode arm offsets rolled out (2026-11-17, later).** Every standing episode of
lane01 (10,977) and lane100 (14,572): joints 1-2 of both arms fitted to the episode's own pooled
DINO part maps, written where the even/odd halves agree within 2° (lane01 75.5 %, lane100 82.1 %).
~2 CPU-s + 0.1 GPU-s per episode. Fresh held-out clicks (visible tips): lane01 25.3 → 19.4 px
(n 11), lane100 17.9 → 13.0 px (n 10); earlier sets 19.7 → 18.7 and 15.7 → 13.7. lane100's
standing episodes (103 h) hold; lane01's (47 h) do not. Details: `priors/onboarding/leju__kuavo-4.md`.

**Kuavo lane01 offsets refitted on the moved head camera (2026-11-18).** All 17,897 lane01 episodes,
refitted on Hugging Face Jobs (12 CPU jobs, DINOv2 on CPU, ~$0.31). At gate 4° the fit passes in
10,177 of 10,983 standing episodes (92.7 %; written as `offset.*`) and 6,481 of 6,914 walking
episodes (93.7 %; stored as `walking_offset.*` and not applied). On 20 episodes re-run on JUPITER
the offsets match to a median of 0.035° (2 gate flips near 4°). Fresh checked clicks: 20.9 → 18.2 px
(n 30), 22.2 → 15.9 px on the formerly gated-out episodes (n 27); earlier sets: 11.8 → 10.6 and
17.6 → 17.6 px. Still close.

### Lane H: small real datasets (2026-11-17)

Real datasets of about 5-60 h with no held-out score or one above ~15 px, outside the other
lanes of the night (HSR, AgiBot, ABC/YAM, OpenNeoData, robocoin lane02/5b28/aloha, xvla, Kuavo,
lane104, DROID, FineART/Kai0/Full Folding/RoboBrain-X0/PrimeBot/G1 children's table). By hours,
the "ready" ones without a held-out score came first: deco50/body35 (45 h), aist-bimanip
schema-01 (46 h, partial), community-v3 unitree-z1-single (9 h), deco50/core28 (5 h). Per
dataset: 10 episodes by `clicks sample` (seed 17), `r4r reconstruct --uncalibrated nan`, sheets
by `clicks make`, one visible fingertip or jaw tip clicked per target (hidden or ambiguous
skipped), `clicks score`. Work files: `r4r-cache/onboarding/laneH/<tag>/`; click sets
`verify/clicks/deco50__body35.json`, `deco50__core28.json`, `community-v3__unitree-z1-single.json`;
untouched overlays (`r4r show --random --seed 0`): `report-2026-11-17/overlays/<tag>.png`.

| dataset | h | n (skipped) | median / p90 px | % width | verdict | finding |
|---|---|---|---|---|---|---|
| deco50/body35 | 45 | 9 (1) | 31.1 / 51.1 → 20.4 / 43.4 (pitch play) | 6.1 → 4.0 | fails (was "ready") | the error follows the neck: click − drawn dv is −60 px at head pitch 0.36-0.39 and +10 to +26 px at 0.66-0.72 (~290 px/rad at f 280). Video-only check of the neck (phase correlation of the wall half of `color_0`): recorded yaw moves the image as modelled (episode 3168, yaw −0.43 rad: 115 px at f 280, gain ~1); pitch steps of 0.08-0.11 rad within that episode move it by 0-1 px instead of ~25, while a 0.39 → 0.96 step in episode 91 visibly tilts the view by ~120 px (~0.75 of the modelled 160). So the recorded pitch does not map linearly onto the camera (dead band, lag, or a different axis); the rig episodes span pitch 0.34-0.85 and absorbed a mean. Overlay: hands drawn ~15-25 px (at 256) below the real ones |
| deco50/core28 | 5 | 10 (0) | 33.3 / 64.6 → 29.8 / 80.6 (pitch play) | 6.5 → 5.8 | fails (was "ready") | same pattern; one 146 px click is probably the other arm (the "left" target's hand appears on either side of the image) |
| community-v3 unitree-z1-single | 9 | 9 (1) | 27.4 / 40.3 | 5.3 | fails | top camera solved per episode (light route, 17 s per episode); 5 of 9 jaws 14-17 px, 4 at 27-44 px with no common direction. Overlay (episode 601): arm on the real one at two of four moments, offset at the start and end |
| trex/trex (Dexmate Vega) | 51 | 10 head (8 wrist skipped) | 15.0 / 21.5 → **8.2 / 11.9** | 2.9 → **1.6** | **passes (head view)** | ee block added (fingertips at `<side>_<finger>_fingertip`). Drawn hands sat above and left of the real ones; the motion and edge checks on 20 episodes outside every click set agreed (median shift (13, 18) and (13, 13) px), so the head mount was turned +4.4° about x and −3.8° about y from them alone: their shift dropped to (−5, 4) / (−3, 2) px, and the held-out clicks to 8.2 px. Wrist views not validated: their targets show only the own hand. `verify/clicks/trex__trex.json`. Overlay (episode 3759, before the turn): arms along the real ones |
| petaldex/petaldex (Marvin + Wuji) | 11 | 5 (8) | 5.5 / 10.1 | 2.4 (224×224) | at the bar, low n | after the ee block (fingertips at the description's `<side>_finger<i>_tip_link`): head-view left-hand clicks 3.6-11.4 px. The right hand is dark on the dark mat at every target (not clickable), the 3 wrist targets show only the own hand. `verify/clicks/petaldex__petaldex.json`. The image-only checks on 20 other episodes give no consistent mount correction (motion (−2, 7) px on 5 usable episodes, edge (−8, −6) px), so none was applied. Overlay (episode 482): head view hands on the real hands at the four moments |
| aist-bimanip/schema-01 | 46 | — | — | — | not scored | no camera calibrated in the priors (focals unknown, cam_high only a start, right base not placed): every episode fails `reconstruct`, `show --random` found nothing to draw after 20 draws |

**deco50 head pitch (2026-11-17, second pass).** Fitted from the video alone: 4,259 frame pairs
up to 4 s apart in 10 body35 episodes spanning pitch 0.46-0.52 rad each (no click episode), same
recorded yaw, vertical shift of the upper image by phase correlation. The camera moves by
−f·Δc with c the recorded pitch through a play (backlash) of width b: on the 376 pairs with
|Δpitch| ≥ 0.05, the residual is 20 px with no play (gain 1), 6.9 px at b = 0.16 and 3-5 px at
b = 0.18-0.30 (mean |error| lowest at 0.20); a plain gain or a lag fits worse. Priors: joint maps
take a `play` (`r4r.rago.robot.backlash`), deco50's `head_pitch_joint` has `play: 0.2`.
Held-out clicks: body35 31.1 → **20.4 px** (n 9, 4.0 %), core28 33.3 → **29.8 px** (n 10; its
color_1 15.4, color_0 65 px with the 146 px other-arm click). Both still fail. A constant mount
tilt from the motion check (image only, 20 other episodes: body35 −8.8°, core28 +2°) moved
body35 to 19.8 px and core28 to 36.7 px; not kept. **Hours passing from lane H: 51 h** (trex,
head view, 8.2 px = 1.6 % after the image-only mount turn; wrists unvalidated). petaldex (11 h)
is at the bar with 5 clicks (5.5 px = 2.4 % of 224). Not reached tonight, by hours:
rdt-ft-data (30 h, 44 px: cam_high per room), robocoin lane21 (22 h, 43/57 px),
humanoid-everyday g1 / h1 (16 / 15 h, 43 / 23 px), robomind2 dual-ur5 (32 h, partial), rw-rl so101 insert-spray (49 h, partial).

### New families (night of 2026-11-17)
Families downloaded as subsets on 2026-11-16, largest first. Held-out clicks are on episodes no
fit or rig used, visible fingertips only, scored at 512 px width. Records: the onboarding file
named in each row.

| family | h | route | held-out median px at 512 (n) | verdict | record |
|---|---|---|---|---|---|
| FineART | 1718 | cam_high per episode from SAM 3 silhouettes (23 of 26 local episodes pass; rig1's start was the 180° mirror); cam_low and wrists at the vendor frames | cam_high 5.8 (15; 4 of 15 over 25 px), cam_low ~13 (5), wrists ~16 (4) | near the bar, not ready (n small, long tails; every episode needs masks and a fit, ~90 CPU-s each, 12 % flagged; run plan in the record). Stations (later): ~7 fixed placements recur over the whole dataset; one camera per station gives 6.9-7.5 px (n 16) with the same tail: fit cost per station, not per episode | `trossen__ai_stationary.md` |
| PrimeBot (AgiBot X2W, 4 robot roots) | 531 | head mount + focal (910 held) from 24 one-time fingertip clicks | head **7.5 (28)**, p90 24.6 | **head ready**; wrists NaN (not calibrated) | `agibot__x2w.md` |
| RoboBrain-X0 | 520 | R1 Lite: galaxea-open-world cameras ported (focals scaled), base odometry correction from one rig; AgileX: wrist mounts and focals at the medians of one-root rigs (camera ~4.5 cm off the gripper axis), front re-fitted per root on CPU | R1 Lite **2.8 % of width ≈ 14 (23, 11 roots)**; AGXCompany(2) 5.4 % (14); Agilex_2nd 6.4 % (6) | **R1 Lite ready (175 h)**; AgileX (345 h) not ready: front tilt and height change per session; Agilex_2nd: Piper firmware joint zero confirmed by its recorded link6 poses (10.0 → 0.1 mm; offsets written), its right-arm error lies along the approach axis (+8-10 cm), not the base (morning 2026-11-17) | `robobrain-x0.md` |
| SharpaDex (495 roots) | 300 | vendor calibration per season, family priors (15 calibrations, 11 robots) | **5.2 (12)** on 5 new robots; 6.2 (10) earlier | **ready** (~14 h of robots without clicks) | `sharpa__sharpadex.md` |
| Kai0 (7 roots) | 181 | top_head per video file (setup) from silhouettes on 36 sample setups; right base from 15 clicks; Piper TCP +3 cm (kai0 priors only) | A/B 17.3 (10, independent); task C 17.4 (9, bimodal) | near the bar, not ready (~2,600 setups, 36 fitted) | `kai0.md` |
| LingYu (22 roots) | 139 | one `ta2.json` for every root (family priors) | head 15.4 (25), wrists 22.9 (19) | head at the bar; wrists fail (fisheye distortion fitted once per camera model: k1 ≈ 0, lens ruled out) | `lingyu__ta2.md` |
| Full Folding (OpenArm) | 131 | — | — | not advanced (wrist fingers drawn too large; fisheye base camera without setup key, focal or start) | `enactic__openarm.md` |
| G1 Children's Table | 58 | head eyes from the hiw-500 refit (same BitRobot head), flange ee; 8 episodes' videos fetched | not clicked (the flange is not identifiable in these views) | priors updated, not validated | `unitree__g1.md` |

**Hours at the bar tonight:** SharpaDex 300 h (every camera), RoboBrain-X0 R1 Lite 175 h (every
camera), PrimeBot 531 h (head only; wrists NaN): ~1,000 h. Near the bar, not ready: FineART
(cam_high on the 26 local episodes only), Kai0 (36 of ~2,600 setups), LingYu head.

**Lessons.**
- A near-symmetric bimanual robot seen from above fits its rest pose under a camera turned
  180° as well as under the right one (FineART rig1). Moving frames tell them apart: render the
  masks against the drawn robot before trusting any static-camera start.
- Descriptions that model the workcell (tabletop, frame) break silhouette fits from above:
  draw only the robot.
- Old clicks taken against a wrong drawing can carry the wrong arm label; score them against
  either arm (FineART 27880: 82.6 px labelled, 1.2 px to the other arm).

**Piper firmware joint zeros (2026-11-17, later).** The recorded end-effector poses of every
RoboCOIN Piper lane (05, 07, 08, 14, 21, 103, 104, 112) and interndata-m1 agilex-dual-arm match
FK of link6 to 0.1-0.3 mm only with j2 +2.04°, j3 −2.04° (Piper firmware S-V1.6-3), as on
xvla-soft-fold; written as `kinematics.offsets`. The ARX datasets (agilex-real, agilex-81e5)
need none. Held-out clicks on the RoboCOIN lanes do not move beyond noise (lane103 12.5 → 15.0, n
7, with its cameras refitted; its 46 calibration clicks 28.9 → 29.0; lane21 42.8 → 44.0; lane104
22.8 → 22.7): their errors are per-setup cameras. Table: `priors/onboarding/agilex__cobot_magic.md`,
"Piper firmware joint zeros".

#### Lane H continued (2026-11-17, morning): rdt-ft-data and so101 insert-spray

Work files are in `r4r-cache/report-2026-11-17/lanes/`.

**rdt-ft-data (30 h): per-setup cam_high not supported; still fails.**
- *Recorded sources.* The upstream (`robotics-diffusion-transformer/rdt-ft-data`) is a split
  `tar.gz` of HDF5 episodes holding `qpos`, images and actions only. There is no calibration.
- *Baseline.* Re-scored on the current priors: 44.3 px (n 11), cam_high 34.2 px (n 8), wrist
  views of the other arm 56-80 px (n 3). The click errors point in no common direction.
- *Rooms.* There is no room label. k-means of cam_high frames (one per task, 272 tasks) mixes
  scenes: this mobile robot's background changes with where it stands, not with the camera.
  The tested setup proxy was the task instead (`station.cam_high` = task, 5-273 episodes).
- *Per-task mount.* `r4r mount … cam_high --bodies link6 link7 link8` ran on the tasks of the
  10 click episodes, with those episodes held out.
  - 4 of 10 tasks have no episode with the arm in cam_high's view: it sees the grippers only at
    its top edge.
  - Only 1 of the other 6 has halves that agree within 1° (t081, a 0.2° rotation).
  - The fitted rotations, 0.2-2.8°, are well below the ~5° the cam_high clicks would need at
    f 360.

  The error is not a per-room or per-task rotation of cam_high. The likelier causes are the
  weakly pinned right arm base (7.6 cm / 14° group disagreement) and the arm kinematics: the
  wrist views of the other arm are at 56-80 px. Nothing was written.
- *Overlay.* `overlays/rdt-ft-data__rdt-ft-data__random-s0.png` (episode 4381): cam_high does
  not see the arms, apart from small drawn fragments at its edges. The wrist views draw the own
  gripper at the bottom centre over the real jaw.
- *Next.* A 10-20 episode rig to pin the right base (as the 2026-11-16 note says), then click
  the wrist views of the other arm again.

**rw-rl so101 insert-spray (49 h): front camera calibrated, end effector added; fails held-out
(54.5 px, n 5).**
- *Recorded sources.* `MINT-SJTU/RW-RL-Dataset` has no calibration: `meta/` holds info, stats,
  tasks and episodes only.
- *Before.* `right_front` had no focal, so it was written uncalibrated (NaN) in every episode.
  The right arm base was a 0.2 m placeholder. The priors had no end-effector block, so nothing
  could be clicked.
- *End effector.* A parallel-jaw block was added from the delivered meshes:
  - fixed jaw tip on `gripper_link` at (−0.0102, −0.0002, −0.1032);
  - moving jaw tip on its link at (−0.0099, −0.0808, 0.0189);
  - TCP 0.1037 m out.

  The overlay draws both own jaws on the real ones in both wrist views.
- *Rig.* 8 episodes (40-740, stride 30), `lanes/so101/rig8.pt`, 2.00 px median, 95 % inliers,
  15.7 min on a GH200, written with `writesave.py`.
  - `right_front`: (−0.209, 0.035, 0.430) m, f 384.5 px, held with 2 cm / 2° ranges.
  - Right base: (0.010, 0.239, 0.001) m, 0.8°. The groups disagree by 4.5 cm / 12°, which are
    its ranges.
- *Held-out clicks.* 10 random episodes (`clicks sample` seed 17, none in a rig). Only 5
  right_front jaw tips are visible; the others are hidden or at the frame edge. Result: 54.5 px
  median (9.8, 25, 54.5, 64.5, 69.5).
  - The three far targets (top of the image, arms reaching) are drawn 55-70 px left of the real
    tips, for both arms. The near target is at 9.8 px.
  - A +6 cm TCP shift would take the median to 27 px.
  - The left-wrist targets of the right arm are drawn where the camera's own jaws are, and the
    right gripper is not in those frames, so they were not clicked.
- *Overlay.* `overlays/rw-rl__so101-insert-spray-pump-bottle-neck__random-s0.png` (episode 81,
  near rest): `right_front` draws both arms on the real ones, and the wrists draw the own jaws on
  the real jaws.
- *Reading.* Right at rest and off while reaching, as the 2026-11-16 note said. This points at
  the arm kinematics (per-arm joint zero offsets of these hobby servos, possibly the TCP depth),
  not the camera.
- *Joint offsets (kept).* The same 8 episodes were re-rigged with a `kinematics` block (5° joint
  prior, 2-frame time prior), `rig8k.pt`, 1.99 px, written. Joint offsets, left / right arm, with
  the groups agreeing:
  - shoulder_lift −11.3 / −12.9°;
  - wrist_flex +7.3 / +6.3°;
  - wrist_roll −8.7 / −8.2°;
  - elbow_flex −2.8 / −3.6°;
  - time offset +0.1 frame.

  The right base groups now agree within 2.3 cm / 1.5° (was 4.5 cm / 12°), and `right_front`
  moved to (−0.192, 0.080, 0.412) m.
- *Held-out after* (the 5 clicks plus 1 from a second sample, seed 18):
  - the median goes from ~40 to 32 px (4.1, 16.5, 23.9, 40.8, 47.2, 52.4);
  - the far targets go from 55-70 to 41-52 px;
  - the near ones are within 4-24 px.

  It still fails. The far targets keep a common offset (drawn ~46 px left), possibly a residual
  `right_front` yaw, not pinned by 3 clicks. More visible far clicks are the next step; most
  right_front targets show the jaws hidden or at the frame edge (6 of 20 were clickable). The
  overlay of episode 81 after the change is unchanged at rest.

## Recorded end-effector poses against forward kinematics (`r4r fkcheck`, 2026-11-17)

`r4r fkcheck DATASET` (`src/r4r/fkcheck.py`, priors `ee_record`, `--block` for a draft) runs on
8 episodes spread over the dataset, ~150 samples each, CPU only, 1-5 min per dataset. Per arm
it reports:
- a model test: the rotation between two frames, recorded against FK, independent of the
  record's frame and tool;
- residuals with the block as written;
- the record's frame and the tool fitted, under a Cauchy loss; `frame_scope: episode` gives
  one frame per episode;
- joint-zero offsets: posterior std, identifiability, agreement between 3 groups of
  episodes;
- per-episode residuals and the record lag (±1 frame).

The synthetic tests (`tests/test_fkcheck.py`) recover ±2°/1.5° offsets to 0.02°, the frame
and the tool to 0.1 mm, one frame per episode, and position-only records. Blocks and logs are
in `/e/scratch/reformo/blanchon1/r4r-cache/verify/fkcheck/` (scratch refused new files late on
the 17th; later logs are in `/e/project1/reformo/blanchon1/tmp/fk/`).

A recorded pose that is the controller's own FK confirms the joint map and the vendor model,
not the robot. Medians are after the frame and tool fit, in mm and deg.

**Exact (< 1 mm), `ee_record` written to the priors where marked (w)**

| dataset | arms | record | median | notes |
|---|---|---|---|---|
| xvla-soft-fold (w) | Piper link6 in base_link | quat xyzw | 0.06 / 0.014 | with the priors' firmware zero (±2.04°): without it 2.6 mm and j2 +2.04 ± 0.01, j3 −2.05 ± 0.01, groups within 0.03° |
| robocoin lane02 (w), lane21 (w), lane104 (w), lane112 (w) | Piper link6 | rpy | 0.02-0.11 | per-episode or dataset firmware zero as written |
| robocoin lane05 (w), lane08 (w), lane14 (w) | Piper link6 in the root, tool turned 90° about z | `eef_sim_pose` rpy | 0.2-0.5 | `eef_sim_pose` is the vendor's FK |
| interndata-m1 agilex-dual-arm | Piper link6, tool 90° | quat wxyz | 0.05-0.3 | the right arm's record matches at lag +1 (0.02 mm) |
| robocoin lane01 Kuavo (w) | `zarm_*7_end_effector` in the root | position only | 0.06 / 0.09 | 3-5 of 8 episodes are 5-91 mm off on one arm (state and record disagree there) |
| robocoin lane00 RealMan (w), lane111 | `*_Link_7` in `*_base_link`, tool −22.8 mm z | rpy | left 0.03; right 1.8 → 0.02 with `r_joint5` +0.72 | lane111's record frame is turned 45° about y |
| robocoin lane06 AgiBot G1 | `arm_*_link7`, one frame per episode | quat xyzw | 0.01-0.28 | the record is in a frame that moves between episodes (391 mm, 16°) |
| agibot-world g1-cohort-04 | `arm_*_link7`, frame 0.30 m above base_link | quat xyzw | 0.00 | the controller's FK; the frame matches the cameras' base |
| rw-rl g2 | `arm_*_link7` in `arm_base_link`, tool 95 mm, 180° | quat xyzw | 0.00 | the controller's FK |
| rw-rl r1lite, galaxea-open-world r1-lite | `*_arm_link6` in `torso_link3` | quat xyzw | 0.00-0.24 | rw-rl: tool 81.5 mm |
| droid (w), robointer-droid (w) | panda_link8 | rpy | 0.00 | the controller's FK |
| habit | fr3_link8, tool turned 180° | rpy | 0.00 | |
| robomind2 dual-franka-real (w) | panda_link8 | quat xyzw | 0.07-0.16 | |
| robomind2 dual-ur5 (w) | tool0 in UR's base (base_link turned 180° about z) | position only | 0.23 | the recorded quaternions are not usable (model test p90 3°) |
| openneodata arx5 | X5A link6, tool +142.6 mm x | rot6d (columns) | 0.3-0.4 | |
| lingyu sort_desk_items | `*_ee` in `*_shoulder_base` | quat xyzw | 0.03-0.11 | |
| molmobot franka-15.15 (w), syngrasp-1b (w), interndata-m1 franka-robotiq, maniskill-sim | panda | quat | 0.00-0.12 | maniskill: one frame per episode (base placed up to 55 mm apart) |
| groot unitree-g1 | wrist_yaw_link | quat wxyz | 0.32 as written (p90 3 mm) | |

**Systematic offsets found**

| dataset | finding | fit | decision |
|---|---|---|---|
| robomind agilex-real (ARX X5A) | j3 +0.89 / +0.89°, j4 −0.83 / −0.83° on both arms; record frame 185 mm from base_link | 0.65 → 0.24 mm; std 0.02-0.03°, 3 groups within 0.15° | Not written: held-out clicks (16) 21.4 → 22.6 px (scene 14.4 → 16.5). The static camera was rigged under the old zero, so a camera refit would decide |
| robocoin lane00 and lane111 RealMan | right arm `r_joint5` +0.72°, both lanes, groups within 0.04° | 1.8 → 0.02 mm (lane00), 0.58 → 0.01 mm (lane111) | Not written: it moves the right gripper 4.7-4.9 mm (2-3 px in the head view), and neither lane has a calibrated camera (lane00's head pose was removed, the wrist mounts never pinned), so clicks cannot score it. 157 h affected (lane00 153.8 h, lane111 3.1 h) |
| interndata-a1-sim agilex-split-aloha | Piper firmware zero (j2 +2.05 / +1.99°, j3 −2.05 / −1.99°) in the simulator too | 2.5-3.3 → 0.2-0.3 mm | Not written: the per-episode hand mounts in its episodes table come from FK under the current zero and would have to be rebuilt |
| robocoin lane07 | episodes 0-1997 (9.9 h) record the old Piper zero, 1998-3044 (4.7 h) the firmware zero, both arms alike; the priors held the firmware zero for the whole dataset | every arm-episode within 0.1 mm of one zero and ≥ 9 mm from the other (all 3045 episodes, every 20th frame) | Written: per-episode `offset.*` in `lane07-agilex-cobot-magic.episodes.parquet`, the dataset-level zero removed. fkcheck on 12 fresh episodes: 0.11-0.12 mm as written (was 10 mm on old-zero episodes). Its cameras are not calibrated yet (focals unknown), so no clicks |
| open-x utokyo-xarm-pick-and-place | the record leads the joints by one frame | lag 0: 1.6 mm (p90 55); lag +1: 0.04 mm | Recorded only |

**Not checked to < 1 mm**

| dataset | why |
|---|---|
| robocoin airbot-mmk2 | `eef_sim_pose` rpy fits best (model test 0.04°), but 0.75-0.96 mm median, p90 3 mm, and no consistent offset |
| robomind2 agilex-81e5 | record rotations unusable (model test p90 88°); position only 0.7 / 1.3 mm, p90 5-10 mm, with many glitches |
| robocoin lane103 aloha | rotations match (model test 0.02°); positions are in a frame that changes within episodes |
| openneodata aloha | known: the record negates joint 1 (field notes); 21 mm |
| airoa-moma-5k HSR | record in the map frame of a moving base: 6.5 mm median with one frame per episode, p90 60 mm; model test p90 1.4° |
| actionnet GR1-T1 | hands 1.4-1.8 mm (p90 7-9), head 0.09 mm (record 0.49 m below `head_pitch_link`) |
| g1-childrens-table | `ee_state` is not FK of `wrist_yaw_link` in any frame tried (model test 4-6°); partial delivery (10 episodes) |
| fetchman, lingyu fold_towel_into_box | partial deliveries: the sampled episodes' data files are missing |
| robomind franka-sim, robomind2 agilex-5b28 / mobile / ark | the record is constant, all zero or has no rotation (earlier notes) |

**Lessons**
- A least-squares fit over pooled episodes is dragged by episodes on another convention.
  Kuavo looked like 5-11 mm until the Cauchy loss; it is 0.06 mm on most episodes and far off
  on a few. The per-episode residuals now show those episodes.
- A joint zero that the record measures exactly can still lose on clicks. The calibrated
  cameras absorbed the old zero (ARX: +1.2 px).
- Equal and opposite offsets on two parallel joints (Piper j2/j3, ARX j3/j4) leave the
  end-effector rotation unchanged. The model test cannot see them; positions can.

## Fisheye support audit (2026-11-17)

**Models.** Two radially symmetric lenses (`r4r.geometry.camera`): pinhole with OpenCV radial
k1-k3, and Kannala–Brandt k1-k4 (`fisheye`; all zero = equidistant). Every render path reads them:
reconstruct, the light route, `checks/render.py` (and parts, candidates, perturb), overlays,
`r4r show`/`preview`, clicks (`cv2.fisheye.projectPoints`), `r4r mount`. The exception was
`r4r silhouette` (centred ideal pinhole): now fixed by warping a fisheye's masks into that
pinhole (`rago/virtual.py`).

| dataset | camera | lens in the priors | status |
|---|---|---|---|
| AgiBot G2 (g2-cohort-01..03, rw-rl g2) | head fisheyes | KB from upstream | recorded lens confirmed by `r4r lines` from zero: within 0.1-1.3 px up to 1.5 rad (equidistant: 6-19 px off) |
| AgiBot G1 (g1-cohort-04, robocoin lane06) | head/back fisheyes | KB from upstream | confirmed: within 0-2.3 px up to 1.2 rad, 4.9 px at 1.5 |
| ActionNet (GR1-T1) | head `top` | recorded fx, equidistant | `r4r lines` k1 0.030, k2 −0.008 written; clicks 19.9 → 20.1 px (n 14), lens not the error (`fourier__gr1t1.md`) |
| airoa-moma-5k (HSR) | hand | KB refined by a rig: [−0.19, 0.14, 0.05, −0.05] | lines give [0.02, −0.04]: 7-10 px apart at 0.6-0.9 rad, and the rig's lens folds back past ~1.3 rad. Unresolved: needs hand-view clicks |
| LingYu (ta2) | head; wrists | head equidistant held (fitted focal); wrists unknown KB | not measured here |
| Full Folding | base (static, per episode) | fisheye, focal 260 guessed | still uncalibrated; the silhouette route now accepts its lens, the focal is still unknown |
| FetchMan (G1 sim) | head | OpenCV fisheye from the simulator | exact |
| abc-130k OAK stations, sharpadex, rw-rl-hil R1 Lite | wrists / tops | KB fitted (upstream rational models, rigs) | unchanged |

**Silhouette warp, one OAK fisheye station** (abc-640 station 16 `top`, KB lens from upstream, the
rig's camera written and ready on priors as the reference). `r4r silhouette` from that camera
(6 fit + 2 held episodes, background-subtraction masks, focal free as in the priors), scored by
the distance to the rig camera: **warped 9.6 cm / 1.3°, focal 284 px; pinhole as before
15.9 cm / 4.3°, focal 255 px** (written 226 px). Both runs are flagged (IoU 0.48 / 0.52,
scatter 1.3 cm / 2.0 cm): the free focal trades with the distance either way. The warp removes
most of the rotation error; a fisheye station still needs its focal held and SAM masks.
(`r4r-cache/verify/fisheye/silwarp.py`.)

**Gaps left.**
- No tangential or rational terms (OAK's 8-14 coefficient models are refitted as KB), no
  unified/double-sphere model (none of the lenses here exceeds 180°).
- The principal point is never fitted (recorded or the image centre); the silhouette fit still
  centres it for plain pinholes.
- The focal is not identifiable from straight lines once a coefficient is free (synthetic: 5 %
  off at 3.5 σ; 24 % off with an unmodelled k2): `r4r lines` holds it.
- No distortion fit from the robot silhouette over many frames; a static fisheye's lens comes
  only from records, rigs with a moving camera, picks or straight lines.
- The silhouette warp drops the field past 65° off-axis.
- Pinholes with visible barrel distortion and no coefficients: DreamDojo GR1 ego, OpenArm
  high-quality-folding, AgiBot X2W raw ZED wrists (candidates for `r4r lines`).

## Render-to-image keypoints pilot (2026-11-17): not adopted (lane02, arx5 per episode and per setup)
DepthWorld DROID-3D calibration (arXiv 2610.08780, App. B.1) on robocoin lane02's cam_high_rgb,
9 held-out click episodes in 8 silhouette-fitted setups (none in its setup's fit), 3 kept frames
each. Script `/e/scratch/reformo/blanchon1/r4r-cache/verify/push/rkp/rkp.py` (one gpu-run job per
run, logs `l02*.log`); nothing written to the lane02 priors.
- **Per frame:** render the description at FK from the current camera (CPU rasteriser: faces
  painted far to near, flat shade by the face normal; each rendered pixel's surface point by
  ray-face intersection), crop render and frame to the same square around the drawn robot (448
  px), RoMa v2 render → frame in batches, keep certainty > 0.5 and cycle < 2 px. Each kept pixel
  gives a 2D-3D keypoint. Refit the episode's camera on the silhouette loss + mean Cauchy
  log(1 + (r/4 px)²) of the keypoints (the `silhouette._descend` parametrisation), 3 rounds of
  render → match → refit. Compared with (a) `silhouette.refine` alone.
- **Appearance** (all frames at the setup camera; robot on black, then over the episode's
  robot-free median background):

| render | kept per frame (median) | kept in all | certainty median | share > 0.5 |
|---|---|---|---|---|
| grey (normal shading) | 0 | 279 | 0.013 | 0.4 % |
| vendor colours (MJCF rgba) | 0 | 332 | 0.013 | 0.5 % |
| colours sampled from the frames (median per body under the change mask) | 3 | 1,427 | 0.054 | 2.7 % |

  Sampled colours give 4-5× more kept matches (the Cobot Magic arms are black; the vendor
  model is light grey). Pasting the render over the frame itself gave thousands of matches,
  but they are the identity (the camera never moved): not usable.
- **Result** (distance of the episode camera to its setup camera, cm; tip click error, px):

| episode | (a) silhouette | (b) + keypoints | clicks setup / (a) / (b) |
|---|---|---|---|
| 1777 | 1.4 | 4.1 | 45 / 43 / 50 |
| 6727 | 4.5 | 4.7 | 89 / 54 / 51 |
| 11844 | 3.2 | 15.5 | 18 / 21 / 19 |
| 1494 | 8.2 | 7.9 | 3 / 50 / 3 |
| 5444 | 8.2 | 1.0 | 75 / 47 / 74 |
| 4852 | 15.9 | 8.7 | 43 / 61 / 44 |
| 13237 | 27.1 | 5.0 | 92 / 60 / 105 |
| 7336 | 14.9 | 19.5 | 81 / 91 / 89 |
| 13220 | 11.2 | 21.1 | 49 / 47 / 20 |

  **Fails both bars:** the episode cameras scatter 1-21 cm from the setup camera (median 7.9
  cm, (a) 8.2 cm), and the click median is not better (setup 49, (a) 50, (b) 50 px). The
  keypoints are too few (median 0-5 per frame in most episodes) and come from the few frames
  where a whole gripper is in view: on lane02 the high camera sees mostly the grippers at the
  image top, the setup cameras put them 40-90 px off (the click errors), and RoMa does not
  pair a 448-px render of two partial grippers with the frame at that offset. Not tried on
  arx5.
- **Throughput (one GH200 slot):** RoMa v2 at 448², 30 pairs/s in batches of 16 (29 at 8; 32
  thrashes, 4 pairs/s), after a torch.compile warm-up (~1 min). The CPU rasteriser takes 0.3-0.9
  s per frame (a Python loop over ~40k faces): a batched GPU rasteriser is needed to keep up.
  At 30 pairs/s, 12 GPU-h are ~1.3 M render-frame pairs: per setup (tens of frames each) the
  matching is negligible; per episode (3 frames × 3 rounds) about 140k episodes.
- **Next, if pursued:** appearance per dataset in a description copy (sampled colours, the
  black covers and cables), a start within ~20 px (clicks or a better setup camera), whole-arm
  views (a far camera such as arx5), and a GPU rasteriser.

**Second round: openneodata arx5 third view (far, whole arms in view): closer, still fails.**
12 clicked episodes in 12 of the 16 written setups (10 facing clicks of the round-3/4 fresh sets
and 2 held-out ones), the same script (`--dataset openneodata/datasets/arx5 --camera third_view
--clicks … --shard …`, log `rkp/arx.log`); a click's error under a refit camera moves its drawn
points by the pinhole difference from the setup camera.
- **Appearance:** sampled colours per link 476 kept matches per frame (median; certainty median
  0.25, 24 % above 0.5) against 6 grey and 4 vendor (1,746 / 1,452 in all against 20,819).
  The ARX arms are dark blue-black; the vendor model is light grey.
- **Scatter** (episode camera to setup camera, median over 12): silhouette alone 4.9 cm, with
  keypoints **2.3 cm** (6 of 12 under 2.5 cm, 5 under 2 cm; 9.2 and 8.1 cm worst). Above the 2 cm
  bar.
- **Clicks** (median, n 12): setup camera **9.0 px**, silhouette alone 19.4, with keypoints
  10.9 px. The keypoints halve the silhouette refit's error but do not beat the held setup
  camera: per-episode refits are not better than the setup's.
- **Verdict: fails** (scatter 2.3 > 2 cm, clicks 9.0 → 10.9 px), so stopped as agreed. Nothing
  written: no description copy (the sampled colours, body → RGB, are in `rkp/arx.json` for a
  later per-dataset description), no priors change.
- Throughput this run: 14-15 pairs/s at batch 8-16 (a shared slot; 30 on lane02's run), the CPU
  rasteriser 0.31 s per frame. A GPU rasteriser would only be worth building if the method
  passed (nvdiffrast on aarch64, or a torch point-splat of the surface samples, since only the
  surface point per pixel is needed).

**Third round: pooled per-setup fits on arx5 setups that fail the gate (2026-11-17): the gate
passes, but the camera does not move.** Six setups that both mirrored-refit samples of the
arx5 lane (`arx5/sil/r2_*.jsonl`, `r2s_*.jsonl`) fail on scatter alone (4074, 1085, 14897,
23245, 11700, 28182; scatter 4.0-7.4 cm, the samples agreeing within 2-4 px). Script
`verify/push/rkp/rkps.py` (results `rkp/ps_{a,b,c}.json`), per setup and per sample, on the
report's own 4 fitted and 2 held-out episodes and its segmentation masks (`sil/masks`,
`sil/masks2`):
- **Right base.** A flagged report keeps no right-base correction, so the report camera and
  the base are refined together (fine scales) on the pooled silhouettes, then the base is held.
  This start reproduces the report's held-out IoU and precision (within 0.01) and sits
  0.7-5.7 cm from the report's camera. With the base held, the per-episode refits scatter less
  than the report's: in `r4r silhouette` each episode's refit also refits the base. 4074 (both
  samples, 2.0 / 1.9 cm) and 1085 (first sample, 1.8 cm) pass the silhouette-scatter gate from
  this start alone.
- **Pooled fit:** 3 rounds of render (sampled colours over each episode's robot-free
  background) → RoMa v2 → one camera refitted on the 4 episodes' silhouettes + keypoints.
  27-860 kept matches per frame, depending on the setup.
- **Gate** (held-out IoU and precision, arms, scatter as each fitted episode refined alone from
  the setup camera):

| setup | sample | IoU / precision | scatter, silhouette refit (cm) | scatter, silhouette + keypoints (cm) | samples agree (px) |
| --- | --- | --- | --- | --- | --- |
| 4074 | 1 / 2 | 0.59 / 0.80, 0.58 / 0.81 | 3.6, 2.7 | **1.3, 1.3** | 1.7 |
| 1085 | 1 / 2 | 0.76 / 0.97, 0.75 / 0.99 | 2.2, 3.2 | **1.5, 0.7** | 2.3 |
| 14897 | 1 / 2 | 0.50 / 0.76, 0.67 / 0.92 | 3.6, 3.0 | **2.3, 1.8** | 5.2 |
| 23245 | 1 / 2 | 0.56 / 0.77, 0.58 / 0.72 | 3.6, 3.4 | **1.2, 1.2** | 3.6 |
| 11700 | 1 / 2 | 0.65 / 0.74, 0.68 / 0.88 | 5.6, 4.2 | **1.6, 2.0** | 4.0 |
| 28182 | 1 / 2 | 0.65 / 0.76, 0.64 / 0.71 | 5.4, 4.8 | **2.3, 2.1** | 1.3 |

  With the per-episode refit also using its keypoints, all six pass both samples and the 8 px
  agreement. Measured as the gate does (silhouette-only refit), the pooled camera still fails
  in 10 of 12 samples (2.7-5.6 cm).
- **The camera hardly moves.** The pooled camera is 1.5-4.5 px over the robot from the
  silhouette start (0.3-4.6 cm, mostly along the view axis).
- **Fresh facing clicks.** 30 unused episodes of these setups (`rkp/ps_clicks.json`,
  `ps_clicks2.json`, blind). 18 of the 30 scene targets were clickable; on the rest a hand, a bag
  or the gripper body hides the tips.

  | camera | median (px, n 18) | p90 (px) |
  | --- | --- | --- |
  | report camera, no right base | 10.6 | 23.3 |
  | silhouette start, sample 1 / 2 | 3.7 / 4.1 | 17.7 / 19.5 |
  | pooled keypoint camera, sample 1 / 2 | 4.8 / 3.9 | 18.0 / 19.1 |

  The right base accounts for most of the gap from the report camera: on 23245 and 28182 the
  right-arm clicks drop from 12-22 to 1-9 px with it. The large errors are the same under every
  camera: 33 px on 14950 (an ambiguous facing gripper, a pose the blind clicker skipped
  elsewhere) and 26-28 px on 1422.
- **Verdict.** The keypoints do not lift these setups by improving the camera. The silhouette
  camera plus its right base is already as good on fresh clicks (3.7-4.1 px). What the keypoints
  change is the scatter measurement: a per-episode refit with keypoints moves 0.7-2.3 cm instead
  of 2-6 cm. A keypoint-scatter gate would pass the same camera, at a GPU cost per setup:
  ~220-240 render-match pairs, 95-170 s per setup on a remote slot, 650-1,000 s on the loaded
  local node.
- **Cheaper routes:**
  - holding the setup's right base in the per-episode refits (it already passes 4074 and
    1085's first sample);
  - the arx5 lane's pixel gate: the starts scatter 2.1-6.4 px.
- Nothing written to `arx5.json`. All six setups pass under the keypoint-scatter gate and both
  samples agree within 5.2 px. `rkp/ps_{a,b,c}.json` hold the cameras and right bases, for the
  arx5 lane to decide.

## VLM pilot: overlay judge and auto-clicks (2026-11-16): not adopted

Two off-the-shelf vision-language models were tested as replacements for the human checks,
on the same 375 clicked targets (27 real click sets) as the DINO checks below. Neither meets
its bar, so neither is in `r4r check` or `r4r.viz.clicks`.

**Data.** Each target's click frame is taken from the DINO-check scenes (current priors,
`--uncalibrated nan`). Frames are about 512 px wide. The truth is the click error.
- *Overlay judge:* each target is shown with its camera as reconstructed and moved 7 ways
  (rotation 1/2/4°, translation 5/10 cm, focal ±10 %). The truth is the click error of the
  moved drawing. There are 3,000 real rows (2,139 bad) and 952 simulated rows (exact cameras,
  truth = TCP displacement).
- *Auto-clicks:* the model points at the fingertips, either on the whole frame or on the zoom
  crop of the click sheets (centred on the drawn jaws, 448 px). The auto-click is the returned
  point nearest the drawn jaws, as a human picks the drawn arm. Its error is then scored as a
  click (`error`).

**1. Overlay judge: `perplexity-ai/pplx-decider-flash-v1.3` (4B, Qwen3.5-4B base).** The
repo is public. Its own code (`source/src`) runs in the SAM 3 overlay env (transformers 5.23,
torch 2.14) without `flash-linear-attention`. Each request carries three images: the raw zoom
crop, the same crop with the robot drawn (translucent green geom hulls, outline, red jaw dots),
and the whole frame with the drawing. Each request asks three questions:
- `noul`: is the drawing on the real robot, with the dots on the fingertips?
- a 4-level alignment `score`;
- `noul`: are the dots away from the fingertips in the crop?

| data | rows | bad | AUC noul / score / crop-noul | Spearman (noul) |
|---|---|---|---|---|
| real, all | 3000 | 2139 | 0.74 / 0.66 / 0.68 | 0.50 |
| real, cameras as reconstructed | 375 | 231 | 0.78 / 0.69 / 0.72 | 0.55 |
| real scene / wrist | 2464 / 536 | | 0.73 / 0.70 (noul) | 0.47 / 0.42 |
| simulated (exact cameras) | 952 | 180 | 0.74 / 0.71 / 0.68 | 0.29 |

The best datasets are agilex-5b28 (0.92), droid (0.84), flexiv (0.85) and xvla (0.84). The
worst are arx5 (0.56), robomind2 piper (0.47), robomind ur5e-real (0.56) and g2-cohort-03
(0.53). On the simulated rows, where the truth is exact, the AUC is also 0.74. So the judge
itself cannot tell a 15 px offset; the clicks' non-camera error is not what holds it back.
This is the best automatic image score so far (motion 0.70, DINO parts 0.64), but it is far
below the 0.9 bar. The 27B `pplx-decider-v1.3` was not tried.

**2. Auto-clicks: `allenai/Molmo2-8B` (points) and `Qwen/Qwen3.5-9B` (grounding,
`point_2d`).** Both run in plain transformers, batch 16, greedy decoding.

| model, input | no point | auto ↔ human click: median / p90 | ≤ 5 px / ≤ 10 px / > 20 px (wrong part or arm) | auto vs human error: ρ, AUC for bad | dataset median error within 5 / 10 px of the human one |
|---|---|---|---|---|---|
| Molmo2-8B, frame | 35 % | 18.8 / 112 px | 11 / 24 / 48 % | 0.57, 0.79 | 10 / 14 of 26 |
| Molmo2-8B, crop | 65 % ("There are none.") | 18.3 / 76 px | 16 / 32 / 48 % | 0.61, 0.84 | 8 / 16 of 23 |
| Qwen3.5-9B, frame | 1 % | 25.2 / 120 px | 6 / 22 / 59 % | 0.51, 0.74 | 10 / 17 of 30 |
| Qwen3.5-9B, crop | 1 % | 18.2 / 83 px | 12 / 29 / 48 % | 0.63, 0.82 | 18 / 24 of 30 |

Per target, about half the auto-clicks land on another part, the other gripper, a held
object or a jaw base, more than 20 px from the human click. On whole frames, Molmo often
points at only one arm or at the nearest grippers of a humanoid. The bar of ~5 px is not met
by either model; their median is about the error being measured. Per dataset, the Qwen crop
median error matches the human one within 5 px on 18 of 30 datasets (abc 17.8 vs 20.4,
g2-cohort-01 25.7 vs 26.4, droid 11.0 vs 13.4). The misses are large: rm2 own3 wrists
69.9 vs 8.8, g2-cohort-03 50.2 vs 7.4, lane02 43.1 vs 67.0. So it cannot replace
validation clicks. With noise this size, the correction from auto-click keypoints (G1
top_head, HSR) was not attempted.

**Throughput** (one GH200, shared with other jobs at 100 % use, plain transformers):
- Decider: 2.2 requests/s (3 images at ≤ 448², 3 questions each); without the
  `flash-linear-attention` and `causal-conv1d` kernels it falls back to PyTorch.
- Molmo2-8B and Qwen3.5-9B: 1.9 images/s.

At these rates, 8 frames for each of ~1,000 setups cost ~1.2 GPU-h. Four frames per episode
on 100k episodes (400k images) cost ~50-60 GPU-h, about 5× the ~12 GPU-h budget. vLLM or the
fast kernels might gain 5-10×, but the scores do not justify asking for them.

Scripts, inputs and results (not in the repo): `/e/scratch/reformo/blanchon1/r4r-cache/vlmchecks/`
(`code/prep.py` builds `data/clicks.pt` and `data/judge.pt` from the DINO-check scenes,
`code/vlm.py` runs the models, `code/ana.py` scores them; `res/judge.parquet`,
`res/point_Molmo2-8B.parquet` and `res/point_Qwen3.5-9B.parquet` hold the raw answers).

## VLM pilot 2: Qwen3.8-27B-FP8 in vLLM (2026-11-16): not adopted

`Qwen/Qwen3.8-27B-FP8` was served by vLLM 0.33.0 with thinking off
(`chat_template_kwargs: {enable_thinking: false}`) and greedy decoding. It was tested as clicker
and as overlay judge on the same inputs as the pilot above (375 real clicked targets, 3,000 real
and 952 simulated judge rows). For the auto-clicks, the 119 simulated targets were added; their
drawn jaws are exact. Neither use meets its bar, so nothing is integrated: no
`r4r.viz.clicks auto`, no `r4r rig --picks` input and no G1 top_head test.

**Auto-clicks.** As in the pilot, the auto-click is the returned point nearest the drawn
target jaws. For the simulated targets, the distance is to the exact drawn jaws. The columns
are the pilot's.

| variant | auto ↔ human click: median / p90 | ≤ 5 / ≤ 10 / > 20 px | ρ, AUC for bad | dataset within 5 / 10 px | sim: median, > 20 px |
|---|---|---|---|---|---|
| crop (the pilot's crop and prompt) | 20.1 / 88 px | 18 / 33 / 50 % | 0.65, 0.82 | 15 / 21 of 30 | 20.8, 53 % |
| crop, arm named, drawn jaws given as a hint point | 18.7 / 74 | 20 / 34 / 47 % | 0.44, 0.71 | 11 / 16 | 10.3, 34 % |
| crop, arm named, both jaw tips | 16.7 / 93 | 17 / 37 / 46 % | 0.65, 0.84 | 15 / 22 | 17.6, 45 % |
| whole frame, arm named + hint, both jaw tips | 18.4 / 70 | 14 / 33 / 46 % | 0.57, 0.79 | 12 / 18 | 10.6, 38 % |
| two steps: gripper box on the frame (named + hint), then both jaw tips in a crop around the box | 16.2 / 80 | 21 / 37 / 45 % | 0.68, 0.85 | 16 / 24 | 19.0, 50 % |

No variant abstains: the model returns a point for every target.
- *Best of the two tips:* the returned point nearest the human click still has an 11 px median
  and is > 20 px off on a third of the targets.
- *Consensus:* the median of the three both-tips variants gives 14.4 px. Keeping only targets
  where the variants agree within 3 px keeps 30 % at 6.7 px, but 23 % of those are still
  > 20 px off.
- *Where the human click is:* many human clicks are on occluded tips, behind a held object or
  under a cloth. The model points at the visible jaw corners.
- *Wrist views:* 20-34 px median, against 15-19 px for scene views.
- *Per dataset (two steps):* close on agilex-real (6.2 px auto ↔ click), xvla (6.2), rm2 ho3
  (8.0) and realsource (8.1). Far on onb_l02 (47.6), rm2 own3 wrists (94.9),
  r1-lite (39.1) and rm2 piper (37.4).

Compared with Qwen3.5-9B (18.2 px, 48 % > 20 px), the 27B model is only 2 px better. The ~5 px
bar is not met.

**Overlay judge** (AUC for > 15 px; the bar is 0.9):

| judge | real, all (3000) | real, cameras as reconstructed (375) | simulated (952) |
|---|---|---|---|
| P(No) for "red dots on the fingertips?" (raw crop + overlay crop + overlaid frame) | 0.74 | 0.76 | 0.69 |
| P(No), the overlaid crop only | 0.69 | 0.69 | 0.71 |
| auto-click (two steps) scored against each moved camera's drawn jaws | **0.85** (ρ 0.70) | 0.85 | 0.66 |
| auto-click (crop, both tips), same | 0.83 | 0.84 | 0.65 |

The auto-click used as judge is the best automatic score so far (pplx-decider 0.74, motion
0.70, DINO parts 0.64), but it is below 0.9. On the simulated rows the truth is the drawn TCP
displacement and the auto-click floor is ~10-20 px, which gives the low AUC there.

**Throughput** (one GH200 shared with other jobs at 100 % use; server at 55 % of the GPU
memory, 96 requests in flight):
- Single-image clicks: 13-15 images/s. The two-step clicker runs at 6.5 targets/s.
- Three-image judge: 7.9 requests/s.
- Server start: 4.4 min on first use (compile), 2 min with the compile cache on the node.

| job | images | GPU-h |
|---|---|---|
| all click sets (375 targets, two steps) | 750 | ~0.1 (mostly start-up) |
| 8 frames × ~1,000 setups (two steps / crop) | 16k / 8k | 0.35 / 0.15 |
| 4 frames × 100k episodes: crop / two steps / 3-image judge | 400k / 800k / 1.2M | 7.3 / 17 / 14 |

Only the single-crop clicker would fit the ~12 GPU-h budget at 100k episodes. Its accuracy does
not justify that run.

**Setup** (not in the repo): `/e/scratch/reformo/blanchon1/r4r-cache/vlmchecks/`.
- `code/qwen.py` is the client and `code/serve.sh` the server job (run through `gpu-run`).
- `code/ana38.py` scores the results; `code/prepuv.py` gives each judge row's moved drawn jaws.
- Results: `res/q38_clicks.parquet` and `res/q38_judge.parquet`.
- Apptainer is not open to this account (container group not signed in JUDOOR). The vLLM env
  is a uv venv packed as one file, `/e/scratch/reformo/blanchon1/containers/vllm-0.33.0-py312-aarch64-cu130.tar.zst`
  (4 GB). `serve.sh` unpacks it into the node's `/tmp`.
- The env has no CUDA toolkit, so DeepGEMM and the FlashInfer sampler are turned off
  (`VLLM_USE_DEEP_GEMM=0`, `VLLM_USE_FLASHINFER_SAMPLER=0`).

## Automatic per-episode checks from DINO features (2026-11-16): not adopted

Two image checks were tested, independent of the solve, against the held-out clicks. Neither
meets the bar on real data, so neither runs in `r4r reconstruct`. The part correction for G1
top_head was later confirmed on 25 held-out episodes and is now the `r4r correct` stage (above,
"Per-episode top_head correction"). The shared feature helper
(`src/r4r/checks/features.py`: DINOv2 ViT-S/14 with registers, through `timm`) stays for other
checks.

**Data.** There are 372 clicked (episode, camera) targets of 27 real click sets (the click sets
above plus the onboarding sets of robocoin lane02/21/103/104, agilex-5b28 and robomind2
dual-franka). Each target's episode was reconstructed again on the current priors
(`--uncalibrated nan`), and its click error recomputed. There are also 72 targets of 6
simulated datasets (molmobot franka and rby1, interndata-a1-sim franka, genie and aloha,
nvidia-kitchen), where the truth is exact. Each target has its click frame plus 7 frames where
an end effector is in view. Every target is also scored with its camera moved by 13 known
amounts: rotations of 0.5–4°, translations of 2–20 cm, focal ±10 %, and combinations. The
truth is the click error after the move (simulated: the projected TCP displacement).

**1. Fingertips by descriptor matching.** The bank holds the DINO descriptors at the clicked
fingertips of the other episodes of the same dataset, from the same kind of view. The search
covers ±20 % of the image width around the drawn jaw points, on features upsampled ×2 at 448 px.
The detected fingertip lies a median 32 px from the click, and within 10 px for only 16 %.
Its error estimate has AUC 0.75 for "click error > 15 px" (ρ 0.48), with |estimate − click
error| at a median 14 px. Grippers are 10-30 px wide, and 16-px patches cannot tell a
fingertip from the rest of the gripper, the other gripper or held objects.

**2. Robot parts by feature classes (robot-feature check and part keypoints).** A linear softmax
classifier maps the patch features to the robot's bodies plus background. It is trained,
leaving the episode out, on the body maps drawn from the reconstruction (convex hull per geom,
painted far to near) of the dataset's other episodes. Each body's drawn silhouette is shifted
to best fit that body's probability map (±15 % of the width, sub-cell peak). The weighted
median of the body shifts near the target end effector (within 25 cm), over the 8 frames,
estimates the pixel error. A Huber Gauss-Newton fit of the camera pose to those part offsets
(body centroid ↔ its shifted pixel) proposes the correction.

| data | rows | bad (>15 px) | AUC | Spearman | median \|estimate − truth\| | truth before → after correction (median) | correction worse by >5 px |
|---|---|---|---|---|---|---|---|
| simulated, 6 datasets | 1547 | 423 | 0.87 | 0.61 | 4.8 px | 6.7 → 4.6 px | 13 % |
| nvidia-kitchen (sim) | 312 | 62 | 0.97 | 0.88 | 2.3 px | 6.8 → 2.3 px | 0 % |
| real, 27 click sets | 4836 | 3529 | 0.64 | 0.38 | 18.3 px | 27.8 → 21.3 px | 17 % |
| real, reconstructed cameras only | 372 | 230 | 0.57 | 0.22 | 15.7 px | 21.1 → 18.7 px | 17 % |
| real, scene views / wrist views | 3406 / 741 | | 0.70 / 0.47 | 0.49 / 0.23 | 15.3 / 29.4 px | 28.0 → 21.3 / 51.6 → 43.9 | 18 / 24 % |

The best real datasets are droid (AUC 0.91, 8 px), flexiv-rizon4 (0.83), agilex-real (0.82) and
rdt (0.81). The worst are g2-cohort-01 (0.41), agilex-5b28 (0.36), rw-rl (0.45) and every
wrist view. In the shared table (`python -m r4r.checks.eval`, method `dino-parts`, by kind), the
AUC is 0.80 for single arms, 0.68 bimanual, 0.59 humanoid and 0.54 fisheye.

**Why not on real data:** the classifier learns from the reconstruction's own drawn bodies. On
the real datasets these carry the error being measured (10-60 px medians). Moving each
training frame's maps by its own estimated offset (one round of self-training) did not help
(lane103: AUC 0.74 → 0.73). Part of a click error is the TCP depth or gripper geometry, which
the body silhouettes do not see. The descriptions' meshes also differ from the real arms
(cables, covers, grippers). On the simulated datasets, where the drawn bodies are exact, the
same code reaches 2-5 px.

**Where the part correction does help: G1 top_head, a per-episode head rotation.** The
remaining top_head error of g1-cohort-04 is a head orientation that changes per episode (G1
arm kinematics, above). The test used 35 episodes: 27 with the training jaw-tip clicks (98
tips) and 8 with held-out clicks, leaving out the six state/video-mismatch episodes and 13647.
The DINO part check used 12 frames per episode and no click. Its pose fit was run in two
forms: rotation only (translation held to 2 mm) and all 6 DoF.

| clicks | episodes | before: median / p90 / ≤ 15 px | rotation only | 6 DoF |
|---|---|---|---|---|
| training tips (not used by the check) | 27 (98 tips) | 15.6 / 35.8 / 47 % | 12.7 / 26.3 / 62 % | 11.8 / 26.5 / 69 % |
| held-out | 8 | 15.6 / 23.8 / 38 % | 6.1 / 20.0 / 75 % | 10.5 / 22.8 / 62 % |

Per episode, the rotation fit lowers the median by more than 5 px on 16 of 35 episodes and
raises it by more than 5 px on 1 (158531, 27.6 → 31.3). Its rotations are 2.6° (median) and
5.4° at most, about the yaw spread the rig refinement found. The error *estimate* does not sort
these episodes (AUC 0.53), so the correction can't be gated on it. It would run on every
episode of such a dataset. On HSR (airoa-moma-5k, 8 held-out heads, 6 DoF), it fixed 3
episodes (16 → 10, 22 → 4, 20 → 8 px), left 4 unchanged and made 1 worse (39 → 52); the
median stayed at ~37 px. Script: `code/g1gather.py` and `code/g1corr.py` (results
`res/g1corr.parquet`). Pooled per HSR unit instead of per episode (hand crops, pooled
alignment maps, generation bias removed), the same part maps give one head mount per unit:
held-out 21.7 → 15.8 px (`priors/onboarding/toyota__hsr.md`).

**The same correction on the GR1 head cameras (2026-11-16, humanoid-heads agent).** It was run
on DreamDojo whole-body `ego` (28 episodes: 47 calibration and 10 held-out fingertip clicks)
and ActionNet `top` (21 episodes: 33 and 10). The scenes were built with
`humanoid-heads/dgather.py` (g1gather generalised) and the rotation fit with
`humanoid-heads/dcorr.py`, with 12 frames per episode and no click. Neither click set is used
by the check.

| dataset | clicks | before: median / p90 | rotation only | 6 DoF | episodes better / worse by > 5 px (rotation) |
|---|---|---|---|---|---|
| DreamDojo | held-out 10 | 15.0 / 32.1 | 13.2 / 19.8 | 14.7 / 25.7 | 7 / 1 of 28 |
| DreamDojo | all 57 | 17.1 / 37.0 | 14.7 / 38.9 | 18.5 / 36.5 | |
| ActionNet | held-out 10 | 18.7 / 38.9 | 19.3 / 32.6 | 16.2 / 25.7 | 6 / 2 of 21 |
| ActionNet | all 43 | 17.3 / 39.1 | 17.0 / 34.7 | 17.3 / 32.5 | |

- DreamDojo: the rotation correction helps about as much as on G1 (2.4° median), but it does
  not reach G1's 6 px.
- ActionNet (fisheye): no gain on the median.
- A bug in the shared scratch projection `dinochecks/code/sc.py`: `project_local` takes the
  pinhole branch for a fisheye whose coefficients are all zero. `dcorr.py` patches it. The
  first ActionNet run without the patch gave a wrong "before" of 24.6 px. The file was left
  unchanged for its owner.
- Results: `dinochecks/res/dcorr_dd.parquet`, `dcorr_an2.parquet`. Not wired in: another agent
  is wiring the G1 version.

**Cost** (if it were used): DINOv2-S features cost 0.3 ms per frame on a GH200 (batch 64, 448
px; 0.6 ms at 644 px). 100k episodes × 2 cameras × 8 frames come to about 8 GPU-minutes. The
CPU side costs ~0.3 s per camera and episode for 8 body maps and shifts, plus the frame decode.

Scripts, the per-target scenes and the result tables (not in the repo):
`/e/scratch/reformo/blanchon1/r4r-cache/dinochecks/` (`code/gather.py` builds the scenes,
`code/pert2.py` runs the part check, `code/kp.py` the fingertip check, `res/v1/*.parquet` and
`res/dino_parts_rows.parquet` hold the results in the shared eval schema).


## AgiBot G1: per-episode correction of the other arm in the hand views, `r4r correct --arms` (2026-11-18)

The hand views see the other arm 1-3.5 cm off, differently in each episode (next section). This
lane added an opt-in per-episode correction to `r4r correct` and validated it on the checked hand
clicks of samples 1-3 and of a fourth fresh sample. **Neither variant is adopted for G1.** The
code stays, opt-in and off by default.

**Method** (`src/r4r/checks/arms.py`, run by the GPU pool `src/r4r/checks/correct_pool.py`):
- `r4r correct <dataset> out/ --arms hand_left:right hand_right:left [--no-head]
  [--arm-mode rotate|shift]`.
- Per wrist camera, a part classifier, the same as the head's. Here these are the two hand
  classifiers trained earlier on 35 non-click episodes (`verify/g1corr/hand/parts`).
- On 12 frames where the other arm's end effector is in the view, the other arm's bodies are
  aligned to their probability maps.
- `shift`: a translation of the other arm (episode frame, prior 3 cm), applied when the solves
  on the odd and even frames agree within 1.5 cm and it is at most 4 cm (`--max-shift`). It
  moves `observation.ee.<arm>.pose`.
- `rotate` (default): a rotation of the wrist camera (`parts.refine`, prior 3°), applied when
  the odd and even solves agree within 1° and it is at most 6°. The camera's own end effector
  turns with it, so the own jaws keep their place in the wrist view. It moves
  `observation.camera.<camera>.pose` and `observation.ee.<own>.pose`.
- The DINO pass is batched per camera on the GPU, as for the head.

**Validation.** Before = the head-corrected shard (`r4r correct`), in-sync episodes only. After =
the same shard after `--no-head --arms`.
- No parameter is fitted on clicks: the classifiers come from other episodes, and the gates
  were set before the fourth sample. So all four samples are held out, and a leave-episode-out
  split adds nothing.
- `rotate` was made the default after the `shift` result on samples 1-3. Sample 4 is the only
  one that is held out for that choice too.
- Sample 4: 40 episodes (seed 20261121), none in an earlier set, 32 in sync. 77 targets: two
  per hand camera on the other arm, and one top_head target in each episode with an applied
  turn. A separate blind-reader agent read them (`pass1` / `pass2`, nothing drawn) and checked
  them: 48 read, then 33 ok, 7 moved, 2 off and 6 skipped. That leaves 40 clicks, 28 of them on
  hand views.

Median px, before → after. "Corrected" = the click's arm and view were corrected in that episode
(for top_head, any applied correction in the episode). Paired change: median, bootstrap 95 % CI.

| mode | clicks | samples 1-3 | sample 4 (fresh) | 1-4 corrected only: paired, better / worse > 2 px |
|---|---|---|---|---|
| shift | hands | 15.4 → 15.8 (n 31) | 19.9 → 18.2 (n 28) | 18.7 → 16.5 (n 37): +0.0 [−3.8, +1.6], 17 / 11 |
| shift | top_head | 13.5 → 15.7 (n 44) | 15.5 → 16.2 (n 12) | 12.1 → 18.1 (n 26): **+5.3 [+0.7, +9.5], 3 / 16** |
| rotate | hands | 15.4 → 15.2 (n 31) | 19.9 → 20.0 (n 28) | 20.1 → 19.1 (n 28): −0.6 [−1.7, +0.9], 8 / 7 |
| rotate | top_head | 13.5 → 14.0 (n 44) | 15.5 → 12.7 (n 12) | 14.9 → 13.0 (n 21): +0.0 [+0.0, +0.1], 4 / 2 |

- *Shift.* It brings the hand views closer, 17 better against 11 worse. But the same arm
  moves off in the head view: 16 worse against 3 better, and on samples 1-3 the shifted arms
  went from 12.3 to 20.8 px in top_head. The arm is where the head sees it, so the shift
  trades one camera for another. The hand-view error is not the arm's position in the world.
- *Rotate.* It turns the wrist camera with its gripper, the reading that fits a sound arm in
  the head view. It changes almost nothing:
  - hand views −0.6 px with a CI across zero;
  - top_head unchanged (the own gripper moves by angle × distance, a few mm);
  - on the fresh sample, hand views where the turn was applied went 12.0 → 14.4 (n 10,
    3 better / 4 worse).
- *Gate.* The odd and even frames disagree in most episodes. With rotate on sample 4, 49 of 80
  camera-episodes were kept for that reason and 21 were applied. The other arm's parts are seen
  in few frames, small and often occluded or blurred, and the 12-frame evidence does not pin a
  per-episode correction down.

**Cost** (`--workers 3`, local GH200 slot; on sample 4 the GPU was shared with other jobs at
100 % utilisation):
- GPU: 0.018-0.030 GPU-s per episode (both hand cameras; 0.59-1.18 GPU-s per 30-40 episodes).
- CPU: 2.9-3.1 worker-s per episode (decoding the 2 × 12 frames, body maps, alignment and three
  solves per camera). The wall time is 17-33 s for 30-40 episodes.
- At G1 scale (171,013 episodes), that would be about 150 CPU-h and 1 GPU-h. It is not
  scheduled.

Per-sample logs, click sets and scores are in `archives/g1-arms-2026-11-18.tar`.

## AgiBot G1 hands and the head pitch on a third fresh sample (2026-11-18)

A third fresh sample: 40 episodes of g1-cohort-04 (seed 20261120), none in any earlier set.
Clicked with the blind reader (`pass1` full frame, `pass2` zoom, nothing drawn) and checked
(`check`): 36 clicks read, 33 kept after the check (31 ok, 2 moved, 3 skipped); 11 on hand views.

**Hand views of the other arm** (all checked hand clicks, samples 1-3: n 32; `r4r correct` does
not touch the hands):

| test | result |
|---|---|
| median error | 15.8 px (sample 1 14.5, n 15; sample 2 29.4, n 6; sample 3 15.2, n 11) |
| state drawn k frames late (−9..+9 at 30 fps) | moving clicks (> 1.5 px/frame, n 20): 15.2 at 0, 13.7 at +3, 22-28 at ±6; still clicks (n 12): 18.2-18.5 for every k |
| one constant pixel offset per hand camera (leave-one-out) | 16.8 px (worse than 15.8) |
| error direction | 18 of 32 in one quadrant (drawn up-left of the click), no consistent vector |

- **Not a lag:** still clicks show the same error at every shift; on moving clicks the best shift is
  +3 frames (0.1 s), worth 1.5 px, within noise.
- **Not a dataset-level mount:** a constant offset per hand camera makes it worse.
- **Per episode, as before** (1-3.5 cm of the seen arm): with no robot id in the episodes, a
  per-unit mount cannot be tested; backlash would need moving clicks in both directions per
  episode, which n 32 does not give. No dataset-level fix is available from clicks.

**Head pitch** (+1.75° on the camera x axis, on top of `r4r correct`, fitted on sample 1's
checked top_head clicks), held out on samples 2 and 3 (in-sync checked top_head, n 27):
14.1 → 13.5 px; paired median difference −3.6 px with a 90 % bootstrap interval of −6.6 to +3.8;
14 clicks better, 10 worse by > 2 px. Sample 2 improves (15.9 → 12.1, n 8), sample 3 does not
(12.3 → 13.5, n 19). **Not adopted:** the held-out gain is not significant.

**G1 cohort-04 with `r4r correct` on sample 3** (in sync, checked, all cameras): **14.2 px** (n 30,
57 % ≤ 15, p90 25.2); top_head 12.3 (n 19), hands 15.2 (n 11). Samples 1 and 3 agree (14.0 and 14.2
px); sample 2 (19.3, n 13) is the outlier. G1 sits just under the bar on two of three fresh
samples; the hands (15-16 px) keep it borderline.

Cost on sample 3: reconstruct 290 s for 40 episodes (CPU), `r4r check` ~52 s per episode,
`r4r correct --workers 2` 0.011 GPU-s per episode. Archive:
`/e/project1/reformo/blanchon1/archives/g1-hands-2026-11-18.tar`.

## Checking clicks (the standard second pass for every click set)

Every new click set gets a blind check before its median is reported (`r4r.viz.reader`):

    python -m r4r.viz.reader check CLICKS.json DIR [--region PX]     # sheets DIR/ck_<i>.png
    python -m r4r.viz.reader checked CLICKS.json DIR ANSWERS.json OUT.json

- Each sheet shows four clicks: a zoom centred on the click with a small circle, a fine lettered
  grid (columns a-x, rows 1-24), and a thumbnail of the frame with the zoomed region outlined.
  Nothing of the reconstruction is drawn. Give `--region` (frame px) for small frames (DROID: 96).
- Per click, ANSWERS.json holds `"ok"` (the circle is on the named fingertip), `["k14", "h"]` or
  `["k14", "m"]` (the tip is in that cell instead), `"off"` (not on a tip, none in the zoom) or
  `"skip"` (not judgeable).
- Score with the checked clicks (OUT.json: `click_checked`; `off` dropped) and report both medians
  and the counts. Name cells from the margins; never read pixel coordinates off grid labels.
- Do not search for a tip blind on the whole frame: without a drawing, which arm or jaw a target
  means is often unidentifiable (left and right arms in top views). `pass1` / `pass2` exist for
  targets where any visible tip will do.

## Click audit: blind re-check of the click sets behind the main verdicts (2026-11-18)

The G1 fresh-sample clicks turned out misread (below). Every verdict rests on agent clicks, so
15 random clicks (seed 0) of each set behind a large verdict were re-checked blind with
`r4r.viz.reader` (`check`): a zoom centred on the old click, marked by a small circle, a
lettered fine grid, nothing of the reconstruction drawn. Per click: `ok` (the circle is on the
fingertip), a moved cell (the tip is elsewhere in the zoom: the corrected click), `off` (not on
a tip, and no tip found in the zoom) or `skip` (not judgeable: tip hidden, blurred, or which tip
is meant unclear).

A first attempt, finding the tip from nothing (`pass1` / `pass2`: full frame with a lettered
coarse grid, then a lettered zoom), failed for a different reason: without a drawing, a blind
reader cannot tell a robot's left arm from its right in most top views, nor which jaw a click
set used; on abc-640 the re-reads were mostly on another tip (median 45 px from the old clicks,
with the old clicks on a tip in 9 of 13 judged). Checking a given click is reliable; finding a
named tip blind is not.

| set (verdict) | ok | moved (median) | off | skip | wrong / judged | old median → checked median (px at 512) |
|---|---|---|---|---|---|---|
| abc-640, first held-out set of 2026-11-16 (`clicks/abc-130k__abc-640x480.json`; not the deciding set) | 9 | 1 (14 px) | 3 | 2 | 4 / 13 | 20.5 → 21.7 |
| **abc-640 fresh sets, all 24** (`yam/w4/fresh/{a,b}640_all`, `{c,d}640_fresh`; the 11.1 px pass) | 15 | 3 (6 px) | 2 | 4 | 5 / 20 | 11.1 → **12.3** (n 22) |
| abc-848, first held-out set of 2026-11-16 (`clicks/abc-130k__abc-848x480.json`; not the deciding set) | 11 | 0 | 1 | 3 | 1 / 12 | 17.0 → 16.1 |
| **abc-848 fresh sets, all 25** (`yam/w4/fresh/{a,b}848_all`; the 10.7 px pass) | 18 | 1 (27 px) | 4 | 2 | 5 / 23 | 10.6 → **8.7** (n 21) |
| DROID heldout2 (7.0 at 320), zoom of 96 px of the 320×180 frame (`--region 96`) | 10 | 0 | 0 | 5 | 0 / 10 | unchanged (no click moved; the stored drawings predate the exterior repair, the 7.0 px stands) |
| FineART station-fit clicks (`clicks/fineart__fineart.stations-2026-11-17.json`, a fitting set) | 11 | 2 (14 px) | 2 | 0 | 4 / 15 | 55.2 → 74.0 (scored on their stored, pre-station drawings) |
| **FineART fresh held-out, all 19** (`nf17/fck/fresh*_high`; the 5.9 px) | 15 | 3 (14 px) | 1 | 0 | 4 / 19 | 5.9 → **5.4** (n 18) |
| G2 cohort-01 facing (8.2) | 12 | 0 | 1 | 2 | 1 / 13 | 6.8 → 7.7 |
| SharpaDex facing (6.7) | 13 | 0 | 0 | 2 | 0 / 13 | unchanged 5.4 |
| PrimeBot facing (23.4, fail) | 15 | 0 | 0 | 0 | 0 / 15 | unchanged 8.9 |
| LingYu set5 (arm base) | 6 | 2 (28 px) | 5 | 2 | 7 / 13 | 15.2 → 15.6 (n 15 → 10) |
| G1 fresh sample 1 (40 clicks) | 29 | 6 | 0 | 5 | 6 / 35 | see below |
| G1 fresh sample 2 (24 clicks) | 5 | 9 | 9 | 1 | 18 / 23 | see below |

- **The abc labels in the first version of this table were wrong:** it audited the first held-out
  sets of 2026-11-16 (`verify/clicks/abc-130k__*.json`), not the fresh sets behind the passes. On
  the fresh sets (all their clicks re-checked): abc-640 11.1 → 12.3 px (5 of 20 judged wrong, the
  moved ones by ~6 px), abc-848 10.6 → 8.7 px (5 of 23 wrong). **Both passes stand.**
- **FineART** fresh held-out (all 19): 4 wrong, 5.9 → 5.4 px; the pass stands. The station-fit
  clicks (a fitting set) are weaker, as listed.
- **DROID:** at a 96 px zoom of the 320×180 frames, 10 of 15 were judgeable, all on the tip; the
  7.0 px stands.
- **Trustworthy as clicked:** SharpaDex, PrimeBot (its fail stands), G2 cohort-01 (≤ 1 wrong click
  in 13-15; medians move < 1 px); abc, FineART and DROID as above.
- **Weak:** LingYu set5 (7 of 13 judged off or moved, several on the background next to the jaw):
  the fail stands, but the number should not be quoted to ±2 px.
- **Typical rate:** across the fresh sets, 15-25 % of clicks are off or moved and the median moves
  by 0.5-2 px. A verdict within ~2 px of the bar needs its clicks checked.
- **G1 sample 2** was clicked from 160 px crops and is mostly wrong (18 of 23); sample 1, the
  same procedure one round earlier, is mostly right (6 of 35 wrong). The misreads are a
  procedure failure (reading coordinates off grid labels), not one camera.

**G1 cohort-04 with checked clicks** (moved clicks replaced, `off` dropped; in-sync episodes):

| sample | clicks | as reconstructed | `r4r correct` | `r4r correct` + 1.75° pitch |
|---|---|---|---|---|
| 1 (30 eps) | in sync 32 (19 eps) | 14.7 | 14.0 (66 % ≤ 15) | — |
| 1 | top_head 17 | 17.7 | 13.0 (p90 18.5) | 9.0 (fitted here) |
| 1 | hands 15 | 14.5 | 14.5 | 14.5 |
| 2 (30 eps) | in sync 13 (12 eps) | 18.4 | 19.3 | 18.4 |
| 2 | top_head 8 | 13.8 | 15.9 | **12.1** (held out) |
| 2 | hands 5 | 26.8 | 26.8 | 26.8 |

- The top_head pitch is fitted on sample 1's checked clicks (+1.75° about the camera x axis on
  top of `r4r correct`; the same value as on the unchecked clicks) and tested on sample 2, which
  no fit saw: top_head 15.9 → 12.1 px (n 8). The pitch is not written to any prior: `r4r
  correct` has no bias option on main; n 8 held-out is thin.
- G1 overall: 14.0 px in sync on sample 1 (n 32), 19.3 on sample 2 (n 13), driven by the hand
  views of the other arm (26.8 px on sample 2, n 5). G1 stays **not confirmed under the bar**;
  the hands are the blocker.

Archive: `/e/project1/reformo/blanchon1/archives/click-audit-2026-11-18.tar` (per set the
targets, the check sheets, the answers and the scores; the G1 shards' click files and scripts).

## AgiBot sync flags: windowed time offsets, the G2 lag and a fresh G1 sample (2026-11-17)

`r4r check` flags ~21 % of G1 cohort-04 and ~29 % of G2 cohort-01 episodes as state/video
mismatched (24 % / 29 % of frames). A constant lag was ruled out on G1 earlier. This pass asks
whether a per-episode or piecewise time offset would rescue them, and confirms the G1 numbers on a
fresh sample. CPU only, except `r4r correct` (one GPU slot). Scripts and results:
`/e/scratch/reformo/blanchon1/r4r-cache/report-2026-11-17/syncwin/` and `.../g1fresh/`
(`experiments/syncwin/` in the repo).

**Windowed offsets** (`r4r.checks.windows`, after SyncHeC, arXiv 2611.02999). Signal per wrist
camera at 10 Hz: the image change of blurred grey frames against the camera motion the joint state
predicts. In 3 s windows (step 1.5 s), each offset within ±1 s is scored by the correlation over the
fast samples only (predicted motion > ~6°/s); each informative window gives its best offset. An
episode is `in sync` (≥ 40 % of windows within 0.15 s of a common offset near 0), `offset` (the same
at a larger offset), `jumps` (agreeing runs at two or more levels), `no fit` or `no motion`.

| sample | episodes (h) | no fit | in sync | constant offset | jumps | no motion |
|---|---|---|---|---|---|---|
| G1 flagged | 21 (0.38) | 65 % h | 28 % h | 3 % h (edge of the search) | 0 | 4 % h |
| G1 unflagged | 10 (0.14) | 0 | 100 % h | 0 | 0 | 0 |
| G2 flagged | 20 (0.35) | 58 % h | 28 % h | 8 % h (edge) | 6 % h (1) | 0 |
| G2 unflagged | 10 (0.18) | 0 | 63 % h | 37 % h (−0.2 s) | 0 | 0 |

- **Re-timing rescues none.** The "offset" and "jumps" episodes sat at the edge of ±1 s; searched
  over ±5 s they become `no fit` (the common offset holds ~10 % of windows). The flagged episodes
  whose state does not explain the video are not shifted copies of it.
- **About a quarter of the flagged hours look in sync** (median best score 0.8-0.9, most windows
  at 0 s, like the unflagged episodes): flags the first stage over-calls.

**Second stage in `r4r check`** (`--sync-windows`, opt-in). On flagged episodes only, the windowed
pass runs; the flag is cleared when the episode is `in sync` over at least
`CheckConfig.sync_windows_min` = 10 informative windows, and `no fit` stays flagged
(`checks.parquet` row `method = sync_windows`, `detail` the class).

- *Spot check* (`r4r show --at` on the 4 fastest wrist moments, top_head read; `syncwin/spot/`):
  of the 12 episodes cleared at a minimum of 8 windows, 11 draw the moving arms on the real ones
  (G1 33024, 48761, 113273, 133937, 141524, 153220; G2 4988, 7407, 7905, 20934, 25704). G2 26016
  (8 windows, labelled off by eye before) draws both arms off the real ones: the minimum was raised
  to 10, which keeps 26016 and 7905 (9 windows) flagged.
- *Returned:* 27 % of the G1 flagged hours and 21 % of the G2 flagged hours in the sample, about
  170 h of G1 cohort-04 and 30 h of G2 cohort-01 at the measured flag shares.
- *Fresh G1 sample* (below, 30 episodes): 11 flagged by the first stage, 2 cleared (102042,
  5773); both are clicked and draw within 4-8 px after `r4r correct`.
- *Cost:* ~6 CPU-s per flagged episode (0.1 CPU-s per second of video; the whole episode's wrist
  frames are decoded at 10 Hz): ~65 CPU-h for G1 cohort-04's flagged episodes, ~15 CPU-h for G2.

**G2 lag** (`kinematics.time_offset`, frames at 30 fps; `q'_t = q(t + δt)` interpolated). The
unflagged G2 episodes peak at −0.1 to −0.2 s in the windowed pass. Re-scored on the 50 held-out
clicks of g2-cohort-01 (46 in sync), reconstructed per offset:

| offset (frames) | −6 (−0.2 s) | −4.5 (−0.15 s) | −3 | 0 | +3 | +6 |
|---|---|---|---|---|---|---|
| in-sync median px | 10.2 | 11.4 | 10.7 | **10.8** | 11.3 | 12.3 |
| in-sync top_head (38) | 9.3 | 9.9 | 9.5 | **9.1** | 10.4 | 11.0 |
| in-sync fast tips (22) | 11.8 | 12.0 | 12.8 | **13.4** | 11.9 | 13.4 |
| paired diff vs 0, all (median, 90 % CI) | +0.58 [0.00, 1.45] | +0.01 [−0.01, 1.00] | +0.01 [0.00, 0.56] | — | +0.01 [0.00, 0.26] | +0.01 [0.00, 0.71] |

No offset improves the clicks paired against 0 (the fast-tip medians move by the same ±1.5 px in
both directions; their paired differences are positive). **Not written.** G1 (64 clicks of
g1-cohort-04, 54 in sync): ±3 frames give paired differences of +0.07 / +0.01 px, in-sync median
16.8 / 16.5 against 15.9 px at 0: left at 0.

**Fresh G1 sample with `r4r correct`.** 30 random episodes of g1-cohort-04 spread over data files
(`r4r.viz.clicks.sample`, seed 20261118), none in an earlier click, classifier, rig or check set;
reconstructed with main's priors; `r4r correct` with the cached classifier (trained on
`verify/g1corr/train`); clicked on visible tips only (top_head jaw tip facing the camera, the other
arm in one hand view per episode; 20 targets skipped: tip hidden, out of view, or the arm not in
the hand view), from 160 px crops centred near the drawn tips.

**Unconfirmed (2026-11-17, evening).** These clicks were read off gridded crops by counting grid
labels, and the readings are unreliable: overlaid on the full frames, several clicks sit 20-80 px
from the real tip while the drawn tip is on it (73854, 52451-type misreads); a second fresh
30-episode sample clicked the same way gave 31.7 px for the same reason. The table below is kept as
a record only. Re-scored with blind-checked clicks in "Click audit" above: in sync 14.0 px (top_head
13.0, hands 14.5) on this sample, 19.3 px on the second; not confirmed under the bar.

| clicks | without correction | with `r4r correct` |
|---|---|---|
| all, 40 on 24 episodes | 19.9 px (42 % ≤ 15) | 15.0 px (50 %) |
| in sync, 36 on 20 episodes | 15.8 px (47 %) | 14.8 px (56 %), unconfirmed |
| in sync, top_head 19 | 20.7 px (42 %) | **14.9 px** (58 %), p90 31 → 20 |
| in sync, hands 17 | 14.8 px (53 %) | unchanged |

- The correction passed its gate on 28 of 30 episodes (93 %); 164861 (9.2°) and 100440 (8.3°)
  were over the 6° limit and kept as reconstructed. Applied rotations 0.5-5.9° (all 30: median 3.4°).
- The earlier 13.2 px (n 49) is not reproduced on the fresh set: 14.8 px in sync, just under the
  15 px bar. The worst top_head clicks remain (160315 62 px, flagged; 135820 57 px, flagged and
  clicked with low confidence; 60041 10.9 → 26.6 after the correction).
- 11 of the 30 episodes were sync-flagged (37 %, above the 21 % of the earlier 100-episode sample);
  9 stay flagged after the second stage.
- *Cost, measured:* reconstruct (fast route) ~23 s wall per episode on CPU (683 s for 30 at 4
  threads, 8 cameras); `r4r check` 52 CPU-s per episode; `r4r correct` 2.3 s GPU wall and 1.7 CPU-s
  per episode after a ~55 s classifier and model load (GH200, slot shared with another job at
  100 % util). Projected for all 171,013 episodes, not run: `r4r correct` ~110 GPU-h and ~80 CPU-h.
  Those 2.3 s were the GPU slot held while the CPU worked.
- *`r4r correct` cost, profiled* (unshared GH200 on jpbl-s01-04, the same 30 episodes, dry run):
  per episode, frame choice 0.08 s, decode 0.5-0.7 s (CPU), DINO + classifier 0.035 s GPU-busy
  (CUDA events; 0.011 s with 10 episodes per pass), body maps, alignment and rotation 1.6 s (CPU;
  `body_maps` ~70 %). `r4r correct --workers N --batch B` (`r4r.checks.correct_pool`) moves all
  CPU work into N worker processes that send their decoded frames to one GPU server, which runs
  DINO, the ×2 upsampling and the classifier on the device for the waiting episodes together and
  returns only the probability maps. With 6 workers: 30 episodes in 25 s wall, GPU busy
  0.036-0.044 s per episode (~2 episodes per pass), corrections identical to the in-process run
  (degrees and part counts of all 30). Projected for 171,013 episodes, not run: ~2 GPU-h busy
  (~0.5 at 10 episodes per pass), ~115 CPU-h, ~40 h wall per node at 6 workers (the GPU slot is
  idle > 95 % of that time).

## Bad unseen episodes: what catches them, and how many are left (2026-11-18)

The 2026-11-18 unseen-episode report drew eight episodes whose overlay is badly wrong. Archive
with frames, sample results and scripts:
`/e/project1/reformo/blanchon1/archives/unseen-bad-episodes-2026-11-18.tar` (`durable/`).

**Diagnosis.**

| episode | what is wrong | caught by | frame |
|---|---|---|---|
| AgiBot g1-cohort-04 49331 | The state does not drive the video. The drawn arms move, but elsewhere than the real ones, in every camera, wrists included. | `r4r check`: sync ρ +0.01, flagged; `--sync-windows`: no fit over 48 windows. The fit check also flagged it. | `frames/agibot-world__g1-cohort-04__ep49331_tophead_tile.jpg` |
| AgiBot g2-cohort-02 11311 | Same: the drawn arms never sit on the real ones (supermarket, mobile). | `r4r check`: ρ +0.13, flagged; windows: no fit over 31 | `frames/agibot-world__g2-cohort-02__ep11311_tophead_tile.jpg` |
| RoboMIND ur5e-real 9622, 10676, 21620 | Frozen arm state: spread exactly 0 while the arm moves in the video. | `r4r check --frozen` | `frames/robomind__ur5e-real__ep9622_tile.jpg` |
| RoboMIND ur5e-real 4947, 11301, 19604 | The same stale record (spread 0.0), but a short reach in a corner of the view changes only 3-4 of 11 sampled frame pairs. | Missed: `--frozen` called them idle (video change 1.3-1.8, under 2). Caught after the fix below. | `frames/robomind__ur5e-real__ep4947_tile.jpg` |

- *Ruled out for the AgiBot pair:*
  - not a frozen state: the arms spread 1.6-1.8 rad;
  - not a station or unit mix-up: single-setup datasets, held calibration;
  - not `r4r correct`: G2 had none, and on G1 its 4.7° turns only top_head, while the wrist views
    are just as wrong;
  - not a broken index: the `meta/episodes` video spans equal the state length (91.6 s and
    51.3 s).
  The earlier lag, time-scale and neighbour-state scans rescued none of these episodes (see
  "Per-episode top_head correction and state/video mismatch" above). These are the known AgiBot
  state/video mismatches.
- *ur5e-real 4947, 11301 and 19604* are not moving-state episodes. None of them is in
  `priors/robomind/ur5e-real.moving-episodes.txt`. Their sessions are calibrated, so the camera
  is right and the arm state is wrong. They need a flag, not per-setup cameras.
- *Why the report drew them.* The draw checked only that the priors calibrate the episode's
  setup, and routed it as production does (`r4r show`, the fast route). Calibration covers
  setups, not episodes, and nothing before the draw runs `r4r check`. 49331's own fit-check
  flag was recorded but not used. The moving-episodes list is a text file that no code reads.

**Changes (branch `unseen-bad-episodes`).**
- `r4r check` now runs the frozen check on every checked episode (`frozen` row). `r4r merge`
  writes `checks.frozen` and a per-episode `valid`:
  - `false` when the episode is sync-flagged or frozen;
  - `true` when both checks ran and passed;
  - `null` when the episode is unchecked, or no calibrated camera was available to measure
    sync on.
  End to end on ur5e-real 4947, 9622 and 1258 (reconstruct, check, merge): `valid` false, false
  and true.
- Frozen check: an arm state that is exactly constant (spread 0) needs only `stale_pairs` = 2
  changing frame pairs, not half of them. A real arm at rest reads encoder noise; a stale record
  reads exactly 0.
- No frame 0 and no final frame in any fit, frame choice, click target or check
  (`r4r.data.episode.usable_steps` / `spread_steps`). The commands affected:
  - `r4r fit` and `r4r rig` (KLT observations, RoMa link instants);
  - the light bursts: the fit check, the light route and `r4r station`;
  - `r4r silhouette` (candidates, mask frames, corrupt-state test);
  - `r4r picks`, `r4r correct` and `r4r mount` (frame choice);
  - the recorded-pose hand-eye and `r4r focal`;
  - `r4r check` moments, `--sync-windows` and `--frozen`;
  - `clicks make` (with or without a state).
  The reconstruction still writes both frames. Overlays and previews still draw them.

**Measured flag rates** (random episodes with local videos, seed 20261119; production route;
`r4r check --sync-windows`; 95 % Wilson intervals).

| dataset | episodes (h) | sync first stage | flagged after windows | share of frames | fit check | frozen |
|---|---|---|---|---|---|---|
| g1-cohort-04 | 100 (1.45) | 16 % | **11 %** [6, 19] | 15 % | 4 % (3 of them sync-flagged) | 0 |
| g2-cohort-02 | 100 (1.53) | 24 % | **23 %** [16, 32] | 24 % | 0 | 0 |
| ur5e-real, frozen check only | 300 | — | — | — | — | **264 (88 %; 90 % of frames)** |
| ur5e-real moving list (control) | 30 | — | — | — | — | 0 |

- ur5e-real: the new frozen flag matches the delivery's moving list exactly on all 330 episodes.
  The 264 frozen episodes are all off the list, and the 36 not frozen are all on it. About 9 of
  the 300 (3 %) have a median video change ≤ 2: the old rule called episodes like these idle,
  the same miss as 4947, 11301 and 19604.
- G1 49331 happened to be in the random sample and is flagged there too.
- Cost (4 threads):
  - reconstruct: G1 ~8.5 s per episode with the fit check, G2 0.15 s;
  - `r4r check --sync-windows`: G1 ~41 s per episode (8 cameras), G2 ~18 s;
  - frozen check: ~1-3 s.

**What is left uncaught** (overlay stills, top_head, 4 moments each; `spot/`).
- *Episodes cleared by `--sync-windows`* (first stage ρ < 0.35, then in sync over ≥ 10 windows):
  - G1: 4 of 5 draw the arms on the real ones. 100500 (cleared over 17 windows) draws both
    grippers 60-90 px above-left of the real ones at its last two moments
    (`frames/g1_100500_top_m3m4.jpg`).
  - G2: 5553 (59 windows) draws them right.
  - With the earlier spot check (1 of 12 cleared wrongly), 2 of 18 cleared episodes are wrong
    clears. The windows themselves do not separate them (17 windows here; 22-59 on good ones).
- *Never flagged:* 8 random episodes per cohort, 0 of 16 gross misses. That alone bounds the
  miss rate under 17 % (95 %). The click sets give a sharper figure: among in-sync clicked
  episodes the known gross misses are G2 1696 (cart, 60 px at ρ 0.43) and G1 95669/141389
  (head rotations past the `r4r correct` gate). That is about 1 in 20 clicked in-sync episodes.
- *Estimate:*
  - wrong clears: 5 % (G1) or 1 % (G2) cleared × ~11 % wrong ≈ 0.1-0.6 % of episodes;
  - gross misses among unflagged: ~2-5 % of episodes, bounded above by 17 %;
  - so of what ships with `valid: true`, about 3 % (1-6 %) of AgiBot G1/G2 episodes are still
    drawn grossly wrong, against 11 % / 23 % caught;
  - on ur5e-real the frozen check matches the moving list, and nothing in that sample is
    uncaught.
- *Not covered:*
  - a mismatch the sync check reads as in sync (a state lagging by < 1 s; 62 % caught at a 1 s
    lag);
  - camera errors (the error estimate is reported, not a flag);
  - episodes whose cameras are all NaN (`valid` null).
  The frozen check's new rule has not been re-run over the 538-row status sample: rows other
  than ur5e-real could gain flags where an exactly constant state meets a moving scene.

## The error tail at its source: AgiBot G1 video order, HSR fingers (2026-11-19)

The two datasets with the most expected bad hours in "Error tail and per-camera risk" below:
airoa-moma-5k (HSR, 741 h) and g1-cohort-04 (382 h). Records:
`/e/project1/reformo/blanchon1/archives/tail-fix-2026-11-19.tar`; per dataset the onboarding
records (`priors/onboarding/agibot__g1.md`, `toyota__hsr.md`) give the detail.

**G1: the "state/video mismatch" was the delivery's video order.** Long recordings were split
into a first part and a continuation (indices ~158k-171k). The video files hold the parts in
recording order, each continuation right after its part, while `meta/episodes` lists the
starts in index order. Every episode after a file's first continuation decoded other frames.
That is the sync-flagged ~21 % (19.8 % of episodes and 24.5 % of frames sit in two-run files),
and 7 of the archive's 9 top_head clicks over 30 px. Shown by the state/video correlation at the
shifted start (ρ 0.56-0.86 against −0.4-0.1), by the files' scene cuts, and by state continuity
(a continuation starts at its part's last state, ≤ 0.012 rad).
- Fix: `r4r video-order` (`r4r.data.video_order`): per video file the merge of its index runs
  in which every continuation directly follows its part (least state jump, dynamic programming);
  the starts go to `priors/<family>/<dataset>.video-starts.parquet`, named by `video_starts` and
  read by `LeRobotTables`. G1: 22,027 of 86,218 camera files reordered, 8 left as delivered,
  26,114 episodes (15.3 %) moved. 1.5 CPU-min for the dataset; nothing per episode ($0).
- Sync on 30 random moved episodes: hand-camera ρ −0.05 → +0.74 (right), +0.08 → +0.58 (left).

Fresh checked clicks (40 never-used episodes, 24 moved and 16 not; top_head facing and the hand
views of the other arm; separate blind reader agents, check pass, arm identity; own-arm error):

| G1 clicks | n | median | p90 | > 30 px | > 50 px |
|---|---|---|---|---|---|
| moved, before (delivered starts) | 36 | 49.2 | 133.6 | 67 % | 47 % |
| moved, after | 45 | **17.2** | 34.2 | 18 % | 7 % |
| not moved (unchanged) | 32 | 20.0 | 41.5 | 19 % | 3 % |
| all after: top_head / hands | 46 / 31 | 16.0 / 20.5 | 31.3 / 42.3 | 11 % / 29 % | 4 % / 6 % |

- Sync flags on the moved episodes 22 of 24 → 2 (no motion; a frozen arm state); 0 of 16 others.
- Dataset scene tail (top_head, moved share 15.3 %): > 30 px ≈ 19 % → 10 %, > 50 px ≈ 7 % → 1 %;
  `qa-risk.json` prior 0.1415 → 0.0733. About 600 G1 hours (24.5 % of frames) go from invalid
  (sync-flagged) to drawn right.
- Left: single-frame top_head errors (4 fresh cameras over 30 px, one rotation past the `r4r
  correct` gate) and the hand views of the other arm (29 % over 30 px), per episode as before;
  6 of 8 archived wrist tail clicks are at rest in the first 2 s with identical states but tips
  spread over 50 px: an arm/mount difference per episode, not lag.
- G2 cohort-01 / 02 share the layout: dry runs move 10,145 / 3,434 episodes, every file resolved.
  Not written (no click check yet): `r4r video-order agibot-world/datasets/g2-cohort-0N --write`.

**HSR: per-frame, no source fix that clears the bar.** Fresh checked clicks (80 never-used
episodes on passing units; reach and fingertips-apart frames; 32 of 149 readable): **13.5 px,
p90 33.6, 12 % > 30 px, 0 % > 50 px (n 32)**. The archive's 15 % includes the hsrd28 unit study.
- Error lies along the fingertips' spread (radial ±17 px, across 7 px); not lag (10 of 12 tail
  episodes peak at 0 over ±2 s); not a fingertip point (mirrored distal offset, LOEO: no gain);
  not per unit.
- Finger opening clipped at 1.16 instead of 1.24 rad (LOEO choice): fresh median 13.5 → 10.5,
  paired −1.4 px [−3.0, 0.0], 13 better / 2 worse, but > 30 px 12 → 12 % (archive LOEO 14 → 11 %,
  median 13.1 → 13.5). The tail does not move: not written.
- Grasps: 2 of 4 fresh and 2 archived tail clicks hold an object while the motor reads past
  contact (−0.1 to −0.9, clipped closed); 45 % of HSR frames read < −0.05. No finger-side reading
  is delivered; the fix is the opening measured per frame in the hand camera (not done).
- Per-frame image refinement: a dark-blob fingertip snap is far worse (41 px); the SAM 3 crop
  check stays as measured in the next section (AUC ~0.7, drawn meshes are HSR collision shapes).

### Video order: G2 cohorts and the audit of every other root (2026-11-19)

**G2 cohort-01 / 02: written.** The same bug as G1 (onboarding `agibot__g2.md`): 10,145 and
3,434 episodes moved, every file resolved; scene-cut share at boundaries 0.13 → 0.56 and
0.14 → 0.55; hand-camera ρ ~0 → +0.52..+0.68 on 20 moved episodes per cohort. 14 fresh moved
episodes per cohort: sync flags 14/14 → 1/14 and 14/14 → 0/14. Fresh checked clicks (blind
reader agents, check pass, arm identity):

| | n | median | p90 | > 30 px | > 50 px |
|---|---|---|---|---|---|
| cohort-01 moved, before / after | 9 / 8 | 79.1 / **8.2** | 98.5 / 32.7 | 89 / 12 % | 78 / 12 % |
| cohort-02 moved, before / after | 14 / 26 | 36.6 / **12.8** | 85.9 / 53.8 | 50 / 23 % | 36 / 15 % |

Cohort-02's remaining tail is its known along-the-gripper error (top_head 50-61 px), not sync.

**A scene-cut gate.** State continuity alone also links unrelated episodes that start and end
at one rest pose: the first audit pass would have "moved" 1,805 YAM and 9,754 UMI-dual episodes.
`r4r video-order` now samples 12 reordered files and writes only when the share of segment
boundaries on a strong cut (frame change > 5× the local median) rises by ≥ 0.2 from the
delivered to the recovered order (G1 0.29 → 0.70, G2 0.13-0.14 → 0.55-0.56; refused below).

**Audit.** All 945 delivery roots: 184 hold video files with more than one run of indices; 122
of them are robot or UMI roots (not geometry twins). Dry runs on those (2 failed: fastumi-dual-arm
has no priors description, roboturk's state is not a column); 71 move nothing (no continuation:
the delivered order is the only one the states allow). Every root that would move episodes, with
the cut gate (sync = flag share on the QA calibration's clicked episodes, where measured):

| root | status | h | episodes in multi-run files | would move | cut share delivered → recovered | sync | |
|---|---|---|---|---|---|---|---|
| openneodata/umi-dual | - | 1,909 | 21% | 9,754 | 0.97 → 0.27 | — | refused |
| openneodata/umi-single | - | 1,095 | 11% | 2,511 | 0.97 → 0.27 | — | refused |
| molmoact2-yam/bimanual-yam | passing | 704 | 13% | 1,805 | 0.92 → 0.21 | 0% | refused |
| robomind2/agilex-5b28c0d50bec | passing | 392 | 6% | 786 | 0.36 → 0.39 | 5% | refused |
| axis/sim-panda-cohort-01 | passing | 3,155 | 0% | 657 | 0.27 → 0.95 | — | **written** |
| robocoin/lane07-agilex-cobot-magic | - | 15 | 33% | 653 | 0.55 → 0.16 | — | refused |
| open-x-embodiment/stanford-robocook | - | 6 | 25% | 597 | 0.63 → 0.08 | — | refused |
| robocoin/lane08-agilex-cobot-magic | - | 7 | 47% | 474 | 0.86 → 0.29 | — | refused |
| hiw-500/hiw-500 | close | 378 | 4% | 390 | 0.03 → 0.48 | 9% | **written** |
| robocoin/lane02-agilex-cobot-magic | close | 114 | 8% | 374 | 0.89 → 0.20 | 2% | refused |
| robocoin/lane14-agilex-cobot-magic | - | 3 | 25% | 345 | 0.96 → 0.10 | — | refused |
| realsource-world/realsource-world | passing | 341 | 4% | 236 | 0.98 → 0.28 | 3% | refused |
| let-base/real-dex-hand-publisher-code-depth | - | 7 | 30% | 174 | 0.97 → 0.34 | — | refused |
| groot-x-embodiment-sim/r1-pro--88b805276a6ee956 | passing | 254 | 58% | 158 | 0.04 → 0.46 | — | **written** |
| openneodata/ur5e | passing | 692 | 13% | 153 | 0.96 → 0.23 | 0% | refused |
| robocoin/lane05-agilex-cobot-magic | - | 44 | 1% | 90 | 0.99 → 0.13 | — | refused |
| let-base/real-dex-hand | - | 6 | 71% | 66 | 1.00 → 0.22 | — | refused |
| community-v3/arx5-bimanual--cdea7d96894d | - | 1 | 45% | 65 | 0.76 → 0.37 | — | refused |
| groot-x-embodiment-sim/r1-pro--27a56b20e8901882 | passing | 75 | 18% | 56 | 0.33 → 0.70 | — | **written** |
| axis/sim-sawyer-cohort-02 | passing | 108 | 1% | 52 | 0.30 → 1.00 | — | **written** |
| groot-x-embodiment-sim/r1-pro--827ad90f08b8bddb | passing | 42 | 51% | 45 | 0.07 → 0.48 | — | **written** |
| groot-x-embodiment-sim/r1-pro--2bfae587997bc55d | passing | 50 | 29% | 44 | 0.04 → 0.48 | — | **written** |
| groot-x-embodiment-sim/r1-pro--3a20c4f8d6b2e140 | passing | 141 | 30% | 44 | 0.08 → 0.56 | — | **written** |
| groot-x-embodiment-sim/r1-pro--44da7833cafa08d9 | passing | 90 | 18% | 44 | 0.00 → 0.46 | — | **written** |
| groot-x-embodiment-sim/r1-pro--0840d309ff8e7a2f | passing | 110 | 92% | 42 | 0.07 → 0.45 | — | **written** |
| groot-x-embodiment-sim/r1-pro--43c40c232369bf8f | passing | 46 | 35% | 36 | 0.07 → 0.48 | — | **written** |
| community-v3/so101-follower--cf1b8ce6c977 | - | 1 | 58% | 30 | 1.00 → 0.26 | — | refused |
| groot-x-embodiment-sim/r1-pro--d2c0af162c8fd19e | passing | 26 | 64% | 30 | 0.04 → 0.48 | — | **written** |
| hy-embodied/hy-embodied | - | 2,165 | 2% | 26 | 0.54 → 0.39 | — | refused |
| robocoin/lane21-agilex-cobot-magic | - | 22 | 1% | 24 | 1.00 → 0.56 | 0% | refused |
| groot-x-embodiment-sim/r1-pro--0613531d77bd3321 | passing | 20 | 27% | 20 | 0.19 → 0.63 | — | **written** |
| open-x-embodiment/uiuc-d3field | - | 4 | 33% | 17 | 0.00 → 0.00 | — | refused |
| groot-x-embodiment-sim/r1-pro--230e7b71e310bc33 | passing | 22 | 27% | 16 | 0.00 → 0.48 | — | **written** |
| groot-x-embodiment-sim/r1-pro--ad209c38c1c94dc0 | passing | 60 | 71% | 16 | 0.11 → 0.56 | — | **written** |
| realomni-10kh/realomni-10kh | - | 9,011 | 0% | 13 | 0.24 → 0.88 | — | **written** |
| groot-x-embodiment-sim/r1-pro--b7b120a290d216f6 | passing | 36 | 84% | 12 | 0.00 → 0.41 | — | **written** |
| groot-x-embodiment-sim/r1-pro--975e46f226578525 | passing | 22 | 25% | 12 | 0.00 → 0.46 | — | **written** |
| community-v3/arx5--fc6cd1abd624 | - | 4 | 8% | 10 | 1.00 → 0.62 | — | refused |
| abc-130k/abc-640x480 | passing | 1,752 | 7% | 9 | 0.08 → 0.77 | 0% | **written** |
| galaxea-open-world/r1-lite | passing | 484 | 0% | 8 | 0.03 → 0.66 | 5% | **written** |
| abc-130k/abc-848x480 | passing | 723 | 4% | 5 | 0.00 → 0.62 | 2% | **written** |
- Written: AgiBot G1 / G2-01 / G2-02, hiw-500 (close; 8 random moved episodes: sync flags 7/8 →
  1/8, the one left a frozen arm state), the two axis sims, 16 GR00T r1-pro sim roots,
  realomni-10kh and four passing roots with 5-9 moved episodes (abc-640, abc-848, r1-lite).
- Refused: every real-robot root whose delivered boundaries already sit on cuts (0.55-1.00):
  their "continuations" are rest-pose coincidences. The high sync-flag rates outside AgiBot
  (actionnet 24 %, deco50 22 %) have no multi-run files: another cause.
- robomind2/dual-franka-real-all-tasks and tianyi-mobile were still running at the time of
  writing (0 % sync flags; 15 and 1 h in multi-run files).
- HSR grasps (follow-up 3): the right per-frame opening fixes the grasp tail clicks (49 → 4,
  40 → 8, 27 → 13 px), but a dark-pixel estimate from the hand camera is worse (fresh 11 clicks
  23.9 → 35.6 px): not adopted (`toyota__hsr.md`).

## Error tail and per-camera risk (2026-11-18, late)

The question: in passing datasets ~11 % of clicked scene cameras are over 30 px while medians
look fine. Which datasets, why, and can a per-episode or per-frame check find them? Code:
`experiments/qa/tail.py` (one row per click), `tail_stats.py` (this table), `ee.py`,
`tipscore.py`, `crops.py`, `verify_eval.py` (the image checks), `src/r4r/checks/tips.py` (the
end-effector check and the risk). Records: `archives/qa-tail-2026-11-18.tar`.

**Ground truth re-checked.** The QA-detector calibration (46 datasets, current priors, clicks
redrawn on the same shards). All 124 passing clicks over 30 px outside 5b28 were checked blind
(`reader check`), then the 57 two-arm scene clicks judged on a tip were given to the blind
arm-identity pass (`reader identity`):

- scene: 67 ok, 7 off (dropped), 14 not judgeable (kept); wrist: 19 ok, 2 off, 1 moved, 12 skip;
- identity: 48 of 49 identified clicks are on the labelled arm. One (realsource 19635) is on
  the other arm and still 116 px off. In 4 cases the nearest-arm truth had hidden a larger
  own-arm error (G1 30040: 120 → 220 px; g2-01 26517: 48 → 117), now scored on the arm seen;
- **the tail is real**: about 9 % of the > 30 px scene clicks were click errors. After the
  corrections, passing datasets: 1,056 clicked scene cameras, 10.9 % over 30 px; the CPU rule
  (`valid` + gates + estimate > 20 px) flags 28 %, catches 57 % and leaves 6.5 % > 30 px and
  1.6 % > 50 px among the unflagged.

**Where the tail is** (passing and close real datasets with clicks; scene cameras, median click
error per camera; 95 % Wilson intervals; ranked by expected bad hours = hours × share over
30 px). The clicks sit on reaching or facing moments (`r4r.viz.clicks`), so these shares are the
harder frames of an episode, an upper side of the per-frame rate. Wrist clicks are the other
arm seen from a wrist camera.

| dataset | status | h | scene cameras | > 20 px | > 30 px (95 % CI) | > 50 px | direction of the > 30 px clicks | causes of the > 30 px clicks | > 30 px at high / low reach | wrist clicks > 30 px | expected bad h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| airoa-moma-5k/airoa-moma-5k | passing | 5,025 | 61 | 36 % (25-49) | 15 % (8-26) | 0 % (0-6) | fingertips (no axis), varies (R 0.36) | lag 3, single 7 | 15 / 15 % | — | 741 |
| agibot-world/g1-cohort-04 | passing | 2,620 | 48 | 38 % (25-52) | 15 % (7-27) | 12 % (6-25) | along the gripper, varies (R 0.17) | lag 1, jaw/depth 1, camera 2, single 5 | 21 / 10 % | 19 % (36) | 382 |
| robomind2/agilex-5b28c0d50bec | passing | 392 | 80 | 50 % (39-61) | 42 % (32-53) | 39 % (29-50) | across the gripper, varies (R 0.39) | lag 3, jaw/depth 4, single 62 | 59 / 48 % | — | 167 |
| robocoin/lane100-leju-kuavo-4 | close | 129 | 14 | 100 % (78-100) | 100 % (78-100) | 50 % (27-73) | along the gripper, constant (R 0.90) | lag 3, jaw/depth 6, single 6 | 100 / 100 % | — | 129 |
| agibot-world/g2-cohort-02 | close | 198 | 20 | 45 % (26-66) | 35 % (18-57) | 20 % (8-42) | along the gripper, constant (R 0.76) | lag 1, jaw/depth 2, arm 1, view 1, single 2 | 60 / 10 % | 22 % (9) | 69 |
| hiw-500/hiw-500 | close | 378 | 22 | 41 % (23-61) | 18 % (7-39) | 0 % (0-15) | along the gripper, varies (R 0.12) | lag 1, jaw/depth 3, single 1 | 29 / 7 % | 67 % (3) | 69 |
| abc-130k/abc-640x480 | passing | 1,752 | 29 | 17 % (8-35) | 3 % (1-17) | 0 % (0-12) | along the gripper, varies (R 1.00) | single 1 | 7 / 0 % | 22 % (23) | 60 |
| robocoin/lane02-agilex-cobot-magic | close | 114 | 80 | 66 % (55-76) | 50 % (39-61) | 28 % (19-38) | along the gripper, varies (R 0.27) | lag 17, jaw/depth 10, camera 9, frame 5, single 9 | 38 / 35 % | — | 57 |
| realsource-world/realsource-world | passing | 341 | 38 | 26 % (15-42) | 16 % (7-30) | 11 % (4-24) | along the gripper, varies (R 0.50) | lag 1, jaw/depth 1, single 4 | 11 / 21 % | 33 % (9) | 54 |
| galaxea-open-world/r1-lite | passing | 484 | 55 | 24 % (14-36) | 11 % (5-22) | 2 % (0-10) | across the gripper, varies (R 0.61) | jaw/depth 1, single 5 | 14 / 7 % | 40 % (10) | 53 |
| openneodata/arx5 | passing | 660 | 65 | 15 % (9-26) | 8 % (3-17) | 2 % (0-8) | along the gripper, varies (R 0.58) | lag 2, jaw/depth 1, single 2 | 9 / 6 % | 50 % (4) | 51 |
| agibot-world/g2-cohort-01 | passing | 516 | 57 | 18 % (10-29) | 9 % (4-19) | 5 % (2-14) | along the gripper, varies (R 0.08) | arm 2, view 1, single 2 | 16 / 0 % | 40 % (5) | 45 |
| abc-130k/abc-848x480 | passing | 723 | 22 | 9 % (3-28) | 5 % (1-22) | 0 % (0-15) | across the gripper, varies (R 1.00) | single 1 | 0 / 9 % | 21 % (34) | 33 |
| molmoact2-yam/bimanual-yam | passing | 704 | 73 | 15 % (9-25) | 4 % (1-11) | 0 % (0-5) | across the gripper, varies (R 0.22) | lag 1, jaw/depth 1, frame 2 | 5 / 2 % | 0 % (5) | 29 |
| dreamdojo-gr1/whole-body | passing | 88 | 48 | 48 % (34-62) | 29 % (18-43) | 2 % (0-11) | fingertips (no axis), varies (R 0.22) | lag 2, single 12 | 24 / 18 % | — | 26 |
| robointer-droid/robointer-droid | passing | 512 | 44 | 9 % (4-21) | 5 % (1-15) | 2 % (0-12) | along the gripper, varies (R 0.96) | lag 1, view 1 | 5 / 4 % | — | 23 |
| robocoin/lane104-agilex-cobot-magic | close | 55 | 38 | 53 % (37-68) | 37 % (23-53) | 16 % (7-30) | across the gripper, varies (R 0.35) | lag 3, jaw/depth 2, camera 10, frame 7, single 41 | 40 / 34 % | — | 20 |
| droid/droid | passing | 512 | 34 | 9 % (3-23) | 3 % (1-15) | 0 % (0-10) | along the gripper, varies (R 1.00) | lag 1 | 6 / 0 % | — | 15 |
| deco50/body35 | close | 45 | 9 | 56 % (27-81) | 22 % (6-55) | 11 % (2-44) | fingertips (no axis), varies (R 0.86) | single 2 | 0 / 40 % | — | 10 |
| robomind/agilex-real | passing | 59 | 30 | 23 % (12-41) | 13 % (5-30) | 0 % (0-11) | along the gripper, constant (R 0.94) | lag 2, single 2 | 20 / 7 % | 17 % (6) | 8 |
| robomind/ur5e-real | passing | 36 | 17 | 35 % (17-59) | 12 % (3-34) | 6 % (1-27) | along the gripper, varies (R 0.45) | lag 1, single 1 | 25 / 0 % | — | 4 |
| rw-rl/r1lite-spray-bottle-head-install | passing | 44 | 21 | 24 % (11-45) | 10 % (3-29) | 0 % (0-15) | along the gripper, varies (R 0.96) | lag 2 | 10 / 9 % | 0 % (1) | 4 |
| humanoid-everyday/h1 | close | 15 | 8 | 62 % (31-86) | 25 % (7-59) | 12 % (2-47) | fingertips (no axis), varies (R 0.90) | single 2 | 50 / 0 % | — | 4 |
| rw-rl/r1lite-tissue-box-replace | passing | 33 | 11 | 27 % (10-57) | 9 % (2-38) | 0 % (0-26) | along the gripper, varies (R 1.00) | single 1 | 20 / 0 % | — | 3 |
| robocoin/lane102-galbot-g1 | passing | 58 | 21 | 10 % (3-29) | 5 % (1-23) | 0 % (0-15) | fingertips (no axis), varies (R 0.85) | camera 2 | 0 / 18 % | 12 % (24) | 3 |
| xvla-soft-fold/xvla-soft-fold | passing | 26 | 79 | 15 % (9-25) | 10 % (5-19) | 1 % (0-7) | across the gripper, constant (R 0.97) | lag 3, single 5 | 13 / 2 % | — | 3 |
| robomind2/dual-franka-real-all-tasks | passing | 178 | 58 | 0 % (0-6) | 0 % (0-6) | 0 % (0-6) | — | — | 0 / 0 % | — | 0 |
| rw-rl/r1lite-plug-charger-to-power-strip | passing | 25 | 20 | 35 % (18-57) | 0 % (0-16) | 0 % (0-16) | — | — | 0 / 0 % | 0 % (1) | 0 |
| openneodata/flexiv-rizon4 | passing | 412 | 1 | 0 % (0-79) | 0 % (0-79) | 0 % (0-79) | — | — | — | — | 0 |
| actionnet/actionnet | passing | 156 | 34 | 15 % (6-30) | 0 % (0-10) | 0 % (0-10) | — | — | 0 / 0 % | — | 0 |
| trex/trex | passing | 51 | 25 | 4 % (1-20) | 0 % (0-13) | 0 % (0-13) | — | — | 0 / 0 % | — | 0 |
| openneodata/ur5e | passing | 692 | 20 | 20 % (8-42) | 0 % (0-16) | 0 % (0-16) | — | — | 0 / 0 % | — | 0 |

- Not in this ground truth (no local videos or no clicked set in the archive): FineART
  (1,718 h, fresh checked median 5.4 px, n 18), Kai0 (≤ 61 h per root), lane01 Kuavo (143 h,
  close), Full Folding (131 h), Galbot lanes 22/105/108, rw-rl shelf/scan; 2,365 of 19,446 real
  passing-or-close hours. Simulated datasets draw from recorded cameras and are not in question.
- **Wrist cameras of passing datasets: 18 % of 186 clicks over 30 px** (7 % over 50): abc
  21-22 % (n 57), G1 19 % (n 36), r1-lite 40 % (n 10), realsource 33 % (n 9). Today no
  per-episode check judges a wrist view (`nan` unless an episode rule fires).

**Causes.** Most cameras have a single click, so episode-level against frame-level can be
told apart on only 120 of 1,377 (episode, camera) pairs. Of the 152 passing scene clicks over
30 px:

- a time shift of ≤ 15 frames brings 23 (15 %) to ≤ 20 px (lag), but 16 % of the good clicks
  also improve by 5 px when shifted, so this is an upper bound; a shift of the tips along the
  approach axis (±10 cm: jaw length, TCP depth) fixes 9 more;
- both scene views of the same frame bad (the drawn arm wrong, not the camera): 2; every
  clicked frame of the camera bad: 4; a good click on another frame of the same camera: 2;
  the rest (110) are single clicks with nothing to compare;
- direction: across the gripper in 61 % of the bad clicks; along it, the click is beyond the
  drawn tip in 27 % and short of it in 34 %; constant within a dataset only for xvla (R 0.97),
  agilex-real (0.94), G2 cohort-02 (0.76) and Kuavo lane100 (0.90; close);
- pose, within each dataset (quartiles of the dataset's clicks): the top reach quartile has
  14 % over 30 px against 5-7 % below it; speed, time in episode, distance from the image
  centre and depth change it by less than the noise (5-11 %). Pooled across datasets, close
  views (TCP < 0.56 m from the camera: 17-24 %) and mid-episode frames look worse, but that is
  the dataset mix (humanoid and head views), not the frame.

**The end-effector check (GPU), measured and not adopted.** `r4r.checks.tips`: in a disk of
96 px (at 512) around each drawn TCP, the robot mask (SAM 3 "robot arm") against the drawn
robot: `ee_m2r` (90th percentile distance from mask pixels to the drawn robot), `ee_d2m` (drawn
gripper to mask), `ee_tip` (mask and drawn extremity along the approach), `ee_shift` (local
shift). Masks either on the full frame (1008 px) or on a crop around each TCP masked at 336 px
by the SAM 3 engine (the crop is 192 px at 512: its pixels are as fine as the full frame's at
1008, for a ninth of the forward cost; 93 crops/s on a shared GH200, eager).

| scores on the clicked frames (passing, 1,173 scene / 131 wrist) | AUC > 30 px | AUC > 50 px |
|---|---|---|
| `ee_m2r`, full frame 1008 | 0.73 | 0.79 |
| `ee_m2r`, crops 336 | 0.70 | 0.76 |
| `ee_d2m` / `ee_tip` / `ee_shift`, crops | 0.63 / 0.65 / 0.58 | 0.68 / 0.68 / 0.61 |
| whole-arm `mask_m2d` (detector lane) | 0.75 | — |
| `r4r check` camera estimate | 0.75 | — |
| dataset tail share (calibration half) | 0.76 | — |
| wrist views, best score | 0.64 | 0.66 |
| logistic: estimate + reach + dataset tail (CPU) | **0.80** | — |
| the same + `ee_m2r`, `ee_tip` (crops) | **0.82** (full frame: 0.83) | — |

- Why so little: the drawn gripper rarely disagrees with the mask only where the click does.
  On good frames the description's meshes differ from the real grippers (cables, covers,
  camera housings, held objects), and SAM 3 misses the gripper alone in 10-70 % of crops
  (no robot in the window: scored NaN, no evidence). On debug sheets of bad clicks the
  discrepancy is visible (`dbg/crop.png` in the archive), but the same size of disagreement
  occurs on good frames.
- **Per camera, on production's frames** (6 per camera: each arm's farthest reach and nearest
  approach, then spread; never the first or last frame; full-frame masks on 27 datasets), the
  worst frame's `ee_m2r` reaches AUC 0.60 (> 30 px) and 0.76 (> 50 px), against 0.71 / 0.80
  for the CPU estimate: a click's error lives on its frame, and six other frames miss it.
- Cost: crops at 336 on rtx-pro-6000 (engine, compiled) $2.7 per million crops; ~5.6 crops per
  scene camera and episode at 4 frames: ~$54 for the 3.6 M scene camera-episodes of the passing
  and close real datasets, above the ~$50 total for a ~0.02 AUC gain over the CPU risk. The
  stage stays in `r4r produce` as an option (`qa.tips`, below) and is off by default.

**The per-camera risk (CPU, adopted).** p(click error > 30 px) of a scene camera from what
every production run already has: `r4r check`'s camera estimate, the farthest reach of a TCP
drawn in that view (m, from its start; `tips.max_reach`), and the dataset's calibrated tail
share (`priors/qa-risk.json`, one value per clicked dataset, (k + 0.5) / (n + 5)):

    p = σ(−1.171 + 0.316 · log1p(estimate px) + 1.052 · reach m + 1.015 · logit(prior))

Fitted on 1,056 clicked scene cameras of passing datasets; tested by halves (thresholds and
priors chosen on half of each dataset's episodes, measured on the other half, 20 splits),
with the CPU rule's flags kept:

| detector (passing datasets, held-out halves) | flagged | recall > 30 / > 50 px | > 30 px kept | > 50 px kept |
|---|---|---|---|---|
| none | 0 % | — | 10.9 % | 4.8 % |
| CPU rule (until now) | 28 % | 57 / 76 % | 6.5 % | 1.6 % |
| CPU rule + risk, 80 % target (`risk_p` 0.109, **default**) | 43 % | 73 / 88 % | 5.1 % | 1.0 % |
| CPU rule + risk, 90 % target (0.053) | 58 % | 84 / 93 % | 4.2 % | 0.8 % |
| CPU rule + risk, 95 % target (0.042) | 65 % | 88 / 95 % | 3.9 % | 0.8 % |
| CPU rule + risk + `ee` crops, 95 % target (clicked frames) | 59 % | 91 / 97 % | 3.0 % | 0.5 % |

- **No detector reaches 95 % recall on held-out cameras at a reasonable flag rate.** The
  95 % target chosen on one half gives 88 % on the other, at 65 % flagged. The residual over
  50 px goes to ~1 %; over 30 px the floor is ~4 %: per-frame fingertip errors on datasets
  whose drawings are otherwise right.
- The risk is mostly the dataset: at the 90 % target it flags all of 5b28, airoa, DreamDojo,
  realsource and 90 % of G1, and almost nothing on DROID, abc, dual-franka, trex. That is the
  honest answer to "which datasets can have such errors": the table above, and per episode the
  `risk` value in `meta/episodes` (`r4r/*` columns, `r4r/record`), which a user can threshold.
- Per dataset (held-out halves):

| dataset | scene cameras | > 30 px | CPU rule: flagged / > 30 px kept / > 50 px kept | risk, 80 % target (≈ 0.109, default): flagged / recall > 30 / > 30 px kept / > 50 px kept | risk, 90 % target (≈ 0.053): flagged / > 30 px kept / > 50 px kept |
|---|---|---|---|---|---|
| robomind2/agilex-5b28c0d50bec | 80 | 42 % | 86 % / 18 % / 18 % | 100 % / 100 % / 0 % / 0 % | 100 % / 0 % / 0 % |
| xvla-soft-fold/xvla-soft-fold | 79 | 10 % | 0 % / 10 % / 1 % | 5 % / 3 % / 10 % / 2 % | 41 % / 10 % / 2 % |
| molmoact2-yam/bimanual-yam | 73 | 4 % | 16 % / 2 % / 0 % | 16 % / 69 % / 1 % / 0 % | 25 % / 2 % / 0 % |
| openneodata/arx5 | 65 | 8 % | 12 % / 5 % / 2 % | 11 % / 43 % / 5 % / 2 % | 32 % / 6 % / 3 % |
| airoa-moma-5k/airoa-moma-5k | 61 | 15 % | 59 % / 8 % / 0 % | 91 % / 94 % / 9 % / 0 % | 100 % / 0 % / 0 % |
| robomind2/dual-franka-real-all-tasks | 58 | 0 % | 0 % / 0 % / 0 % | 0 % / — / 0 % / 0 % | 0 % / 0 % / 0 % |
| agibot-world/g2-cohort-01 | 57 | 9 % | 14 % / 6 % / 2 % | 26 % / 58 % / 6 % / 2 % | 49 % / 4 % / 1 % |
| galaxea-open-world/r1-lite | 55 | 11 % | 18 % / 7 % / 0 % | 54 % / 67 % / 9 % / 0 % | 75 % / 10 % / 0 % |
| agibot-world/g1-cohort-04 | 48 | 15 % | 40 % / 3 % / 0 % | 68 % / 90 % / 5 % / 0 % | 90 % / 6 % / 0 % |
| dreamdojo-gr1/whole-body | 48 | 29 % | 58 % / 30 % / 5 % | 99 % / 96 % / 71 % / 29 % | 100 % / 0 % / 0 % |
| open-x-embodiment/fractal20220817 | 48 | 4 % | 12 % / 5 % / 2 % | 16 % / 0 % / 4 % / 2 % | 42 % / 6 % / 3 % |
| robointer-droid/robointer-droid | 44 | 5 % | 30 % / 3 % / 0 % | 33 % / 42 % / 5 % / 0 % | 45 % / 6 % / 0 % |
| realsource-world/realsource-world | 38 | 16 % | 8 % / 17 % / 11 % | 81 % / 77 % / 20 % / 16 % | 100 % / 0 % / 0 % |
| actionnet/actionnet | 34 | 0 % | 68 % / 0 % / 0 % | 66 % / — / 0 % / 0 % | 66 % / 0 % / 0 % |
| droid/droid | 34 | 3 % | 6 % / 3 % / 0 % | 5 % / 0 % / 4 % / 0 % | 10 % / 5 % / 0 % |
| robomind/agilex-real | 30 | 13 % | 3 % / 14 % / 0 % | 47 % / 34 % / 17 % / 0 % | 91 % / 21 % / 0 % |
| abc-130k/abc-640x480 | 29 | 3 % | 0 % / 3 % / 0 % | 2 % / 0 % / 4 % / 0 % | 20 % / 5 % / 0 % |
| trex/trex | 25 | 0 % | 4 % / 0 % / 0 % | 5 % / — / 0 % / 0 % | 5 % / 0 % / 0 % |
| abc-130k/abc-848x480 | 22 | 5 % | 5 % / 5 % / 0 % | 6 % / 0 % / 4 % / 0 % | 34 % / 6 % / 0 % |
| robocoin/lane102-galbot-g1 | 21 | 5 % | 29 % / 0 % / 0 % | 49 % / 100 % / 0 % / 0 % | 61 % / 0 % / 0 % |
| rw-rl/r1lite-spray-bottle-head-install | 21 | 10 % | 48 % / 18 % / 0 % | 64 % / 6 % / 20 % / 0 % | 96 % / 33 % / 0 % |
| openneodata/ur5e | 20 | 0 % | 85 % / 0 % / 0 % | 83 % / — / 0 % / 0 % | 83 % / 0 % / 0 % |
| rw-rl/r1lite-plug-charger-to-power-strip | 20 | 0 % | 25 % / 0 % / 0 % | 27 % / — / 0 % / 0 % | 27 % / 0 % / 0 % |
| robomind/ur5e-real | 17 | 12 % | 65 % / 33 % / 17 % | 82 % / 40 % / 39 % / 23 % | 90 % / 44 % / 22 % |
| open-x-embodiment/language-table | 17 | 6 % | 47 % / 0 % / 0 % | 57 % / 100 % / 0 % / 0 % | 80 % / 0 % / 0 % |
| rw-rl/r1lite-tissue-box-replace | 11 | 9 % | 9 % / 0 % / 0 % | 35 % / 100 % / 0 % / 0 % | 58 % / 0 % / 0 % |
| openneodata/flexiv-rizon4 | 1 | 0 % | 0 % / 0 % / 0 % | 60 % / — / 0 % / 0 % | 100 % / 0 % / 0 % |

- Cost: `reach` adds ~0.13 CPU-s per episode to the `qa` step (cluster; 5b28 smoke run), no
  GPU; on HF cpu-upgrade that is ~$0.6 for the 2.64 M episodes of the passing and close real
  datasets.

### Kuavo lane100 tail at its source (2026-11-19)

The lane100 row above (100 % of 14 facing clicks over 30 px, "along the gripper, constant") scored
the palm, the only end-effector point the output had, against fingertip clicks. Fixed in the
priors (`leju__kuavo-4.md`, 'lane100 tail: fingertips, left hand, head camera'): fingertips
delivered for lanes 01/100/19, the left dexhand's fingers mirrored from the right (1.5 cm off),
the head camera moved by (1.8, 1.0, 3.3) cm. Fresh never-used facing/reach clicks, checked, own
arm, n 59: palm as delivered 45.4 px (> 30 px 85 %); fingertips on main 17.9 (37 %, > 50 px 12 %);
as written 15.7 (32 %, 7 %); with the per-episode offsets refitted on the moved camera (gate 4,
sample; rollout ~$0.25) 12.4 (27 %, 7 %). Half of what is left is card-pinch gestures that the
hand state records as a closed fist. `priors/qa-risk.json` lane100 0.7632 -> 0.3047 (19 of 59 >
30 px as written).

### 5b28 tail at its source (2026-11-19)
Of the 5b28 row above (80 cameras, 42 % > 30 px): auto-20223's large errors are mostly stale arms (one
arm's state exactly constant while its wrist view moves; 860 Piper episodes, 19.6 h), now failed by the
frozen check (`frozen_stale_arm`): the earlier checked clicks go 41 -> 33 % > 30 px (n 179 -> 147). A
fresh hard set (reach and facing, 32 own-arm clicks on 32 never-used episodes, checked): 13.0 px, p90
45.1, 19 % > 30, 9 % > 50; per-episode silhouette cameras, joint offsets, focal and distortion leave it
unchanged; prior 0.4059 -> 0.1757. `agilex__cobot_magic.md`, '5b28 tail at its source'.

## Automatic per-episode error detector (2026-11-18)

*Extended the same night by the per-camera risk (reason `risk`, on by default), and an optional
end-effector check: 'Error tail and per-camera risk' above, with re-checked clicks.*

The goal: every output episode carries a per-camera verdict (`ok`, `flagged`, `nan`), computed
without clicks or looks, and few bad cameras remain among the unflagged. Code:
`r4r.checks.masks.camera_verdicts` (finalize of `r4r produce`), the mask QA
(`r4r.checks.masks`), `experiments/qa/` (`detect.py` measures the detectors, `run.py` the
calibration runs). Records, tables and scripts:
`/e/project1/reformo/blanchon1/archives/qa-detector-2026-11-18.tar`.

**Ground truth.**
- Every click and target file in the r4r archives, the r4r cache and the audit tree (1,656
  files at 13:36), plus the archives written after that (calibval, Galbot, PrimeBot, ...).
  Targets are merged per (dataset, episode, camera, frame, arm, metric), with the blind-checked
  click preferred.
- 46 datasets with at least 8 clicked episodes whose videos are local: 1,632 episodes, at most
  80 per dataset (checked ones first). Kai0 and most PrimeBot roots have no local videos.
- Each set re-run on the current priors: `r4r produce --skip qa` (reconstruct, correct, check,
  frozen; setup stages skipped). 38 datasets ran on HF Jobs (one cpu-upgrade job each); the 8
  that failed to submit or whose priors read cluster-only side tables (robomind, robomind2,
  trex, xvla, fractal, language-table) ran on the login node. Then the masks (SAM 3, local GPU)
  and the clicks redrawn on the same shards.
- Truth per (episode, scene camera): the median click error at 512 px wide.
  - The error is to the nearest drawn tip of either arm. On overlays, realsource 19635
    (339 px) and agilex-real 9489 (240 px) draw the arm right but were clicked on the other
    arm: a label mix-up, not a drawing error.
  - Clicks on an episode's first or last frame are dropped.
  - Good is ≤ 20 px, bad is > 30 px; the 20-30 px band counts only in the residuals.
- 1,377 scene cameras with a truth; 1,063 in passing datasets, of which 122 are > 30 px
  (11 %), 5 % > 50 px and 2 % > 100 px.
- Wrist cameras get no verdict from either detector (`nan` unless an episode rule fires). Their
  mask scores do not follow their click error (AUC 0.53-0.60 on 80 wrist rows; 'First mask
  calibration' below).

**Detectors** (a camera is flagged when any rule fires; scene cameras of passing datasets,
1,063; recall on bad cameras at > 30 / > 50 / > 100 px; residual = the share > 30 / > 50 /
> 100 px among the unflagged):

| detector | GPU | flagged | recall > 30 / > 50 / > 100 | false flags (≤ 20 px) | residual > 30 / > 50 / > 100 |
|---|---|---|---|---|---|
| none | — | 0 % | — | — | 11 % / 5 % / 2 % |
| `valid`: sync or frozen | no | 4 % | 11 / 17 / 18 % | 3 % | 11 / 4 / 1 % |
| gates: fit check, setup fallback, `r4r correct` past its gate | no | 7 % | 11 / 19 / 12 % | 6 % | 11 / 4 / 2 % |
| `valid` + gates | no | 11 % | 20 / 33 / 24 % | 9 % | 10 / 4 / 1 % |
| `r4r check` camera estimate > 20 px | no | 22 % | 48 / 62 / 88 % | 16 % | 8 / 2 / 0 % |
| **`valid` + gates + estimate > 20 px (chosen)** | **no** | **28 %** | **57 / 75 / 88 %** | **22 %** | **7 / 2 / 0 %** |
| `valid` + gates + estimate > 10 px | no | 48 % | 74 / 85 / 88 % | 41 % | 6 / 1 / 0 % |
| masks: `mask_m2d` > 3 px | yes | 27 % | 54 / 71 / 88 % | 21 % | 7 / 2 / 0 % |
| `valid` + gates + `mask_m2d` > 3 px | yes | 32 % | 61 / 79 / 88 % | 27 % | 7 / 2 / 0 % |
| `valid` + gates + `mask_m2d` > 2 px | yes | 43 % | 74 / 87 / 100 % | 37 % | 5 / 1 / 0 % |
| `valid` + gates + estimate > 20 px + `mask_m2d` > 3 px | yes | 40 % | 70 / 85 / 88 % | 33 % | 6 / 1 / 0 % |
| `valid` + gates + (estimate > 10 px and `mask_m2d` > 2 px) | yes | 31 % | 61 / 77 / 88 % | 25 % | 7 / 2 / 0 % |

- Over all 46 datasets (failing ones included, 1,377 cameras, 17 % > 30 px), the chosen rule
  flags 32 %, catches 58 / 70 / 83 % and leaves 10 / 3 / 0 %. The mask rule (`valid` + gates +
  `mask_m2d` > 3) flags 42 %, catches 72 / 82 / 92 % and leaves 8 / 2 / 0 %.
- Per episode (an episode is bad when its worst scene camera is; flagged when any of them is),
  passing datasets, 988 episodes: the chosen rule flags 30 %, catches 57 / 76 / 88 % and leaves
  7 / 2 / 0 %. The masks flag 34 % and leave 7 / 2 / 0 %.
- **The masks add little where the CPU estimate exists.** At equal flag rates the two are
  within a few points of each other, and together they lower the > 30 px residual by one point
  for 12 points more flags. 99.9 % of the clicked scene cameras have a CPU estimate. So SAM 3
  runs by default only on scene cameras without one (`qa.masks: nocam`).
- **No threshold reaches a near-zero residual at 30 px.** The floor is ~5-6 %, even when half
  of the cameras are flagged. A click measures one frame, so a 30-50 px error is often a
  fingertip at full reach, a jaw model or a lag that the silhouette does not show; two clicks
  on different frames of one camera agree poorly (ρ 0.37). The detectors do find the gross
  errors. Among the unflagged cameras of passing datasets, 2 % are over 50 px (5 % before) and
  0 % over 100 px (2 % before; 15 of 17 > 100 px cameras are flagged).
- A per-dataset mask threshold, chosen on half of the dataset's clicked episodes and tested on
  the other half (`detect.py`, 2-fold, 20 splits), reaches ≤ 5 % residual on no dataset that
  has bad cameras. The threshold stays pooled. A relative rule (`max(t, k × the dataset's median
  mask_m2d)`) misses whole-setup errors and does worse.
- **SAM 3 prompts for the gripper alone** ("gripper", "robot gripper") return empty masks; "robot
  hand", "end effector" and "claw" cover less than "robot arm" and contain the click no more
  often (20 frames, 5 datasets). There is no gripper-only mask; the mask QA stays on "robot arm".
- **SAM 3 cost**: the input is fixed at 1008 px (smaller inputs fail in the model's position
  embeddings), and the batch size changes nothing on the measured GPUs:

  | GPU (HF flavour, $/h) | frames/s, bf16, batch 8 / 32 | $ per million frames |
  |---|---|---|
  | L4 (`l4x1`, 0.80) | 3.8 / 3.8 | 58 |
  | A10G (`a10g-small`, 1.00) | 5.1 / 5.3 | 52 |
  | L40S (`l40sx1`, 1.80) | 10.8 / 10.8 | 46 |
  | H200 (`h200`, 5.00) | 30.6 / 33.3 | 42 |
  | GH200 (cluster login node, shared, 100 % busy) | 10.9 / 11.1 | — |

  `torch.compile` needs a C compiler that the HF image lacks (not measured). Six frames on every
  scene camera of the passing and close real datasets (3.6 M camera-episodes, 21 M frames) would
  cost ~$900 on H200, against ~$2 for the cameras without a CPU estimate. The shared SAM 3 batch
  engine (another lane) will replace `r4r.checks.masks.segment`'s model loop.

**Per dataset** (chosen rule; clicked scene cameras of the calibration set; small samples, so
a 0 % is an upper bound of a few percent, not a zero):

| dataset | status | scene cameras clicked (> 30 px, > 50 px) | flagged | recall > 30 px | false flags (≤ 20 px) | > 30 px among unflagged (before) | > 50 px among unflagged (before) |
|---|---|---|---|---|---|---|---|
| abc-130k/abc-640x480 | passing | 29 (1, 0) | 0 % | 0 % | 0 % | 3 % (3 %) | 0 % (0 %) |
| abc-130k/abc-848x480 | passing | 22 (1, 0) | 5 % | 0 % | 5 % | 5 % (5 %) | 0 % (0 %) |
| actionnet/actionnet | passing | 34 (0, 0) | 68 % | — | 66 % | 0 % (0 %) | 0 % (0 %) |
| agibot-world/g1-cohort-04 | passing | 51 (10, 8) | 41 % | 80 % | 30 % | 7 % (20 %) | 3 % (16 %) |
| agibot-world/g2-cohort-01 | passing | 57 (5, 2) | 14 % | 40 % | 9 % | 6 % (9 %) | 2 % (4 %) |
| airoa-moma-5k/airoa-moma-5k | passing | 61 (9, 0) | 59 % | 78 % | 51 % | 8 % (15 %) | 0 % (0 %) |
| dreamdojo-gr1/whole-body | passing | 48 (14, 1) | 58 % | 57 % | 52 % | 30 % (29 %) | 5 % (2 %) |
| droid/droid | passing | 34 (1, 0) | 6 % | 0 % | 6 % | 3 % (3 %) | 0 % (0 %) |
| galaxea-open-world/r1-lite | passing | 55 (6, 1) | 18 % | 50 % | 14 % | 7 % (11 %) | 0 % (2 %) |
| molmoact2-yam/bimanual-yam | passing | 76 (6, 0) | 17 % | 50 % | 15 % | 5 % (8 %) | 0 % (0 %) |
| open-x-embodiment/fractal20220817 | passing | 48 (2, 1) | 12 % | 0 % | 10 % | 5 % (4 %) | 2 % (2 %) |
| open-x-embodiment/language-table | passing | 17 (1, 0) | 47 % | 100 % | 44 % | 0 % (6 %) | 0 % (0 %) |
| openneodata/arx5 | passing | 65 (5, 1) | 12 % | 40 % | 11 % | 5 % (8 %) | 2 % (2 %) |
| openneodata/ur5e | passing | 20 (0, 0) | 85 % | — | 81 % | 0 % (0 %) | 0 % (0 %) |
| realsource-world/realsource-world | passing | 38 (6, 4) | 8 % | 0 % | 11 % | 17 % (16 %) | 11 % (11 %) |
| robocoin/lane102-galbot-g1 | passing | 21 (1, 0) | 29 % | 100 % | 26 % | 0 % (5 %) | 0 % (0 %) |
| robointer-droid/robointer-droid | passing | 44 (2, 1) | 30 % | 50 % | 28 % | 3 % (5 %) | 0 % (2 %) |
| robomind/agilex-real | passing | 30 (4, 0) | 3 % | 0 % | 4 % | 14 % (13 %) | 0 % (0 %) |
| robomind/ur5e-real | passing | 17 (2, 1) | 65 % | 0 % | 73 % | 33 % (12 %) | 17 % (6 %) |
| robomind2/agilex-5b28c0d50bec | passing | 80 (34, 31) | 86 % | 94 % | 78 % | 18 % (42 %) | 18 % (39 %) |
| robomind2/dual-franka-real-all-tasks | passing | 58 (0, 0) | 0 % | — | 0 % | 0 % (0 %) | 0 % (0 %) |
| rw-rl/r1lite-plug-charger-to-power-strip | passing | 20 (0, 0) | 25 % | — | 8 % | 0 % (0 %) | 0 % (0 %) |
| rw-rl/r1lite-spray-bottle-head-install | passing | 21 (2, 0) | 48 % | 0 % | 44 % | 18 % (10 %) | 0 % (0 %) |
| rw-rl/r1lite-tissue-box-replace | passing | 12 (2, 0) | 8 % | 50 % | 0 % | 9 % (17 %) | 0 % (0 %) |
| trex/trex | passing | 25 (0, 0) | 4 % | — | 4 % | 0 % (0 %) | 0 % (0 %) |
| xvla-soft-fold/xvla-soft-fold | passing | 79 (8, 1) | 0 % | 0 % | 0 % | 10 % (10 %) | 1 % (1 %) |
| agibot-world/g2-cohort-02 | close | 20 (7, 4) | 45 % | 86 % | 18 % | 9 % (35 %) | 9 % (20 %) |
| deco50/body35 | close | 9 (2, 1) | 89 % | 100 % | 100 % | 0 % (22 %) | 0 % (11 %) |
| hiw-500/hiw-500 | close | 22 (4, 0) | 55 % | 25 % | 69 % | 30 % (18 %) | 0 % (0 %) |
| humanoid-everyday/h1 | close | 8 (2, 1) | 88 % | 50 % | 100 % | 100 % (25 %) | 0 % (12 %) |
| robocoin/lane02-agilex-cobot-magic | close | 80 (40, 22) | 38 % | 65 % | 7 % | 28 % (50 %) | 14 % (28 %) |
| robocoin/lane100-leju-kuavo-4 | close | 14 (14, 7) | 100 % | 100 % | — | — (100 %) | — (50 %) |
| robocoin/lane104-agilex-cobot-magic | close | 38 (14, 6) | 50 % | 43 % | 50 % | 42 % (37 %) | 16 % (16 %) |
| deco50/core28 | ? | 10 (4, 2) | 50 % | 25 % | 75 % | 60 % (40 %) | 40 % (20 %) |
| habit/habit | ? | 9 (3, 0) | 56 % | 67 % | 50 % | 25 % (33 %) | 0 % (0 %) |
| primebot-challenge/official_data--robot_data--full_task_batch1_train | ? | 8 (0, 0) | 0 % | — | 0 % | 0 % (0 %) | 0 % (0 %) |
| primebot-challenge/official_data--robot_data--partial_task_batch3_train | ? | 8 (0, 0) | 0 % | — | 0 % | 0 % (0 %) | 0 % (0 %) |
| rdt-ft-data/rdt-ft-data | ? | 8 (4, 2) | 62 % | 75 % | 100 % | 33 % (50 %) | 0 % (25 %) |
| robocoin/lane103-aloha | ? | 80 (16, 7) | 26 % | 25 % | 27 % | 20 % (20 %) | 8 % (9 %) |

- The flag rate depends on the dataset more than on its error. Humanoid and mobile heads,
  where the estimate moves with the body, flag much more than their bad share: ActionNet 68 %,
  openneodata ur5e 85 % (third view mostly NaN), ur5e-real 65 %, airoa 59 %. Static views flag
  little: abc 0-5 %, DROID 6 %, dual-franka 0 %, xvla 0 %.
- Residuals over 10 % among the unflagged in passing datasets: realsource 17 % (6 bad, none
  flagged: right-arm reach tail, `docs/production.md`), 5b28 18 % (the ARX group and the
  unrecorded right arm of auto-20223; 86 % flagged), agilex-real 14 %, ur5e-real 33 % (n 17),
  dreamdojo 30 % (the reaching hands, p90 40-49 px), r1lite spray 18 % (n 21). They are a
  per-frame tail of a passing dataset, not gross errors: the > 50 px residual is ≤ 5 % on all
  of them but realsource (11 %) and 5b28 (18 %).
- Truth and detector are scene-camera only: wrist views get `nan` (unless an episode rule
  fires), so a wrong wrist mount is not caught per episode. It is a dataset-level error that
  the status validation measures.

**What a user gets.** `meta/episodes` (`r4r/*` columns, `r4r/record`) `qa` per episode and camera (`docs/output-spec.md`):
`flagged` with its reasons (`sync`, `frozen`, `fit`, `fallback`, `correct`, `check`, `qa`),
`ok`, or `nan`. Dropping the flagged cameras of a passing dataset loses ~28 % of its scene
cameras. In this calibration it removes 57 % of the > 30 px, 75 % of the > 50 px and 88 % of
the > 100 px errors: 7 % of the kept cameras are > 30 px (11 % before) and 2 % > 50 px (5 %).

### First mask calibration (2026-11-18, afternoon; priors of that time, labelled-arm truth)

The goal: a statistical statement over every episode of a dataset, not only its clicked ones.
That needs a cheap automatic check, run on large random samples or on every episode, that
predicts the click error. Code: `src/r4r/checks/masks.py`, the `qa` step of `r4r produce`,
`experiments/qa/` (calibration, picks, sample runs, statistics). Superseded by the tables above (current priors, nearest-arm truth, the CPU rule).

**The check** (`r4r.checks.masks`). Per scene camera of an episode:
- 6 frames spread over the episode, never the first or last, where a TCP is drawn in view;
- SAM 3 ("robot arm", bf16) masks them on a GPU, in its own environment;
- the robot is drawn from the production shard (`r4r.checks.render`, the lens as written) at
  512 px wide and compared with the mask. Scores, in px at 512 or shares:

| score | what |
|---|---|
| `mask_m2d` | mean distance from the mask's pixels to the drawn robot (capped at 64): real robot with nothing drawn on it |
| `mask_distal` | mean distance from the drawn gripper (bodies within 12 cm of a TCP) to the mask |
| `mask_tip` | distance from the drawn TCP to the mask |
| `mask_shift` | 2D shift of the drawn robot that best matches the masks (pooled over frames) |
| `mask_iou`, `mask_precision` | 1 − IoU, 1 − share of drawn pixels on the mask |
| `mask_chamfer` | mean of drawn → mask and mask → drawn |

Wrist views are left out by default: their scores do not follow their click error (AUC
0.53-0.60 on 80 wrist rows).

**Calibration set.** Every click and target file in the r4r archives, the r4r cache and the
audit tree (1,656 files) was harvested. Targets were deduplicated, with checked clicks
(`click_checked`) preferred. Datasets with at least 14 clicked episodes whose videos are local
were kept: 30 datasets, 1,124 episodes (up to 60 per dataset), 1,130 scene-camera rows. 46 %
of these rows rest on checked clicks. Each dataset's clicked episodes went through `r4r
produce` (setup stages skipped; `r4r check` ran on the first 15 datasets). The clicks were
redrawn on those shards (`r4r.viz.clicks redraw`). The truth per (episode, camera) is the median
click error at 512 px. Many sets are failing or older ones (lane02, lane103, lane104, 5b28
before its fix, xvla), so 18 % of the episodes are over 30 px.

**How well each score predicts the click error** (Spearman ρ; AUC for a click error > 30 px).

| score | scene cameras (1,119): ρ / AUC > 30 / AUC > 20 | episodes, worst scene camera (1,106): ρ / AUC > 30 / > 50 / > 100 | on the clicked frames themselves (912): ρ / AUC > 30 |
|---|---|---|---|
| **`mask_m2d`** | **0.34 / 0.72 / 0.69** | **0.32 / 0.68 / 0.75 / 0.85** | 0.38 / 0.75 |
| `mask_shift` | 0.36 / 0.70 / 0.68 | 0.34 / 0.66 / 0.71 / 0.81 | 0.40 / 0.75 |
| `mask_iou` | 0.32 / 0.70 / 0.68 | 0.20 / 0.60 / 0.64 / 0.68 | 0.38 / 0.72 |
| `mask_chamfer` | 0.28 / 0.68 / 0.67 | 0.17 / 0.59 / 0.63 / 0.70 | 0.32 / 0.71 |
| `mask_distal` | 0.24 / 0.64 / 0.63 | 0.11 / 0.55 / 0.59 / 0.62 | 0.27 / 0.65 |
| `mask_precision` | 0.24 / 0.64 / 0.64 | 0.13 / 0.56 / 0.58 / 0.59 | 0.26 / 0.65 |
| `mask_tip` | 0.12 / 0.56 / 0.54 | 0.07 / 0.52 / 0.54 / 0.59 | 0.13 / 0.58 |
| `r4r check` camera estimate (`camera`: motion, else edge shift; 678 rows) | 0.35 / 0.70 / 0.69 | 0.24 / 0.61 / 0.65 / 0.70 | — |
| `r4r check` motion / edge | 0.33 / 0.69, 0.32 / 0.67 | 0.24 / 0.61, 0.25 / 0.60 | — |
| `r4r check` sync (1 − ρ) | 0.04 / 0.51 | 0.03 / 0.49 | — |

- A logistic combination of the mask scores, fitted leaving one dataset out, gives AUC 0.71
  (> 30 px) and 0.72 (> 50 px): no gain over `mask_m2d` alone.
- `r4r check`'s per-episode camera estimate (the `camera` row of `checks.parquet`) is as good as
  `mask_m2d` per camera (0.70) but weaker per episode (0.61, and 0.70 for > 100 px against
  0.85). It needs no GPU. It is not wired into the flags; `mask_m2d` is.
- A threshold relative to each dataset's median (`max(3 px, 2 × median)`) flags 15 % instead of
  35 %, but catches 47 % of the > 100 px episodes instead of 88 %: most gross errors are a whole
  setup or dataset wrong (lane104, lane02, 5b28 stations), and a relative rule cannot see them.

**Why no score reaches a high AUC at 30 px: a click measures one frame.** Two clicks on the same
frame (two arms or jaws) agree well: ρ 0.83 (168 pairs). Two clicks on different frames of the
same episode and camera agree poorly: ρ 0.37, AUC 0.60 for > 30 px (25 pairs). The error moves
within an episode: reach, depth of the TCP, lag, the jaw model. Scored on the clicked frames
themselves, the mask scores reach only 0.75: a 20-30 px click error is often a fingertip error
the silhouette does not show (the jaw model, a gripper close to the lens, cables). The masks see
gross errors: an arm drawn elsewhere, an unrecorded arm, a wrong setup camera. Example: 5b28
episodes 20300-20410 (station auto-20223, right arm not recorded): clicks 140-270 px, `mask_m2d`
7-11 px.

**Threshold.** The flag is set on the episode's worst scene camera, `mask_m2d` > 3 px at 512
(`QaConfig.flag_method`, `flag_px`; per dataset `qa.flag_px` in `priors/production.json`).
Calibration set, per episode:

| `mask_m2d` over | flagged | recall > 30 px | > 50 px | > 100 px | flagged that are > 30 px | unflagged: share > 30 px, median |
|---|---|---|---|---|---|---|
| 2 px | 49 % | 68 % | 76 % | 90 % | 26 % | 11.6 %, 10.1 px |
| **3 px** | **35 %** | **57 %** | **70 %** | **88 %** | 30 % | 12.4 %, 10.8 px |
| 5 px | 22 % | 46 % | 60 % | 80 % | 38 % | 12.9 %, 11.1 px |
| 10 px | 9 % | 23 % | 31 % | 45 % | 46 % | 15.7 %, 12.1 px |

The flag rate differs per dataset with the masks. Humanoid and mobile heads, where SAM's "robot
arm" covers body parts and other robots (ActionNet 88 %, hiw-500 95 % at 3 px), score high even
where the clicks pass. Fixed arms and static views score low (dual-franka 0 %, abc 0-14 %,
DROID 24 %). So `qa_flagged` means *review*; it does not mark an episode invalid (`valid` in
`meta/episodes` (`r4r/*` columns, `r4r/record`) stays on the sync and frozen flags).

**Cost** (GH200 shared with other jobs, 4 CPU threads, loaded login node):
- GPU: 0.096 s per masked frame (20,217 frames over 32 runs), plus ~10 s to load SAM 3 per
  shard. At 6 frames per scene camera, that is 0.6 GPU-s per episode with one scene camera and
  ~1.2 with two. G1 has 4 scene cameras (head and back fisheyes): 2.4 GPU-s.
- CPU: ~1 s per episode with one scene camera (HSR sample: 0.97 CPU-s, against 0.52 for
  `r4r check` and 0.18 for the frozen check). G1 with 6 cameras scored took 8 s; wrists are now
  off. Frame decode is in the GPU job's wall time.

## Automatic per-episode checks (2026-11-16)

The question was whether some cheap CPU check, independent of the solve, can replace clicking
fingertips on held-out episodes. Code is in `src/r4r/checks/`, and `r4r check` runs it.

**Ground truth.**
- *Clicks:* the 26 click sets above, re-reconstructed with the current main (G1 hand mount and
  HSR fingertips included) and redrawn. The truth per (episode, camera) is the median click
  error; a camera is bad above 15 px. This gives 207 scene-camera and 67 wrist-camera rows,
  123 / 54 bad.
- *Synthetic:* 6 episodes each of molmobot rby1-pick-10, interndata-a1-sim arx-lift-2 and
  agilex-split-aloha, nvidia-kitchen panda-omron-mobile (exact cameras), robomind agilex-real,
  g2-cohort-02 and dual-franka-real (cameras that pass). Each camera is moved by 1, 2, 5, 10
  and 20 cm, by 1, 2, 5, 10 and 20°, and its focal by ±10%. The truth is the median
  displacement of the robot's surface points (`r4r.checks.perturb`).
- *State/video mismatch:* the same episodes with their state taken 1 s and 3 s late, plus G1
  episodes 96635 and 23969, which the G1 agent found out of sync (their hand-camera motion does
  not follow the arm).

Results are in `/e/scratch/reformo/blanchon1/r4r-cache/checks/results/` (parquet per dataset,
in the shared table of `r4r.checks.eval`). Run `python -m r4r.checks.eval RESULTS… --clicks
CLICKS… --by kind` to reproduce the tables.

| idea | what | clicks: AUC >15 px / >30 px, Spearman ρ (scene cameras) | synthetic (scene cameras): AUC, ρ, \|estimate − truth\| | CPU per episode | correction (median click px before → after) | verdict |
|---|---|---|---|---|---|---|
| 1 motion agreement | 2D shift maximising the overlap of the drawn robot's silhouette change with the frame difference (still camera, 8 pairs 0.3 s apart) | 0.70 / 0.79, 0.45; with gain ≥ 0.1 (64% of rows) 0.78 / 0.86, 0.62 | 0.84, 0.69, 5.6 px | 0.5–1.2 s per scene camera (3 s on 7-camera G1) | 18.2 → 16.8; 51 of 204 worse by >5 px | estimate kept, not a flag |
| 2 edge alignment | 2D shift minimising the truncated chamfer distance from the drawn outline to Canny edges (8 frames) | 0.67 / 0.76, 0.39 | 0.83, 0.67, 5.4 px | 0.3–0.7 s per scene camera | 18.1 → 18.5; 61 of 207 worse | estimate kept, not a flag |
| 1+2 | motion shift when its gain ≥ 0.1, else edge (`r4r check`'s `error_px`) | 0.71 / 0.83, 0.49 | — | as above | not applied | reported |
| 1b sync | rank correlation of image change and the motion the state predicts (silhouette change, or the camera's own motion), 16 pairs | — (measures timing, not pose: DROID 29119 with its camera 87 px off reads ρ 0.8) | 1 s / 3 s state lag, per episode: AUC 0.94 / 0.98; flag at mean ρ < 0.35: 3.4% of episodes, 62% / 88% of lagged ones; G1 96635 (ρ −0.17) and 23969 (0.31) flagged | 0.1–2 s | — | **integrated: the `sync_flagged` episode flag** |
| 3 rest template | first frames of episodes with the same starting pose: measured image shift vs the drawn robots' shift, per episode relative to the others | scored only 21 of 359 camera rows (4 datasets: aloha, yam, flexiv, HSR): random held-out episodes rarely start within 3 cm of each other. On those, AUC 1.00 (n 18, 9 bad), ρ 0.81 | — | ~0.1 s | 14.5 → 13.3, 4 of 18 worse | promising where episodes start at one rest pose; too little coverage to integrate (a per-setup reference episode is needed, as HABIT's period scan has) |
| 4 setup screening | the shift's distance from its (dataset, camera) median | 0.65 / 0.73 (motion); with the absolute shift 0.72 / 0.82 | — | free | — | no gain over the absolute shift |
| distal | 1 and 2 restricted to the end-effector bodies (what the clicks measure) | motion 0.61, edge 0.54 | — | +0.5 s | worse (19.9 / 25.6) | dropped |

**By dataset kind** (motion, scene cameras, AUC >15 px / ρ): arm 0.68 / 0.39, bimanual
0.72 / 0.62, fisheye 0.85 / 0.70, humanoid 0.79 / 0.61, mobile 0.57 / −0.20. On DROID alone it
is 1.00 (the bad per-episode extrinsics 29119 and 74644 are found). The sync check per kind
(scene cameras, 1 s lag): fixed arms and bimanual rigs 0.96–1.00 (abc, droid, aloha, arx5,
flexiv, ur5e, xvla, yam, agilex, dual-franka, the franka sims); humanoid and mobile heads
0.57–0.94 (G2 0.71–0.73, HSR 0.68, hiw-500 0.84, r1-lite 0.83). Wrist cameras: 0.85 overall.

**Why the camera estimates are not green.**
- *The clicks measure more than the camera.* On ur5e, xvla, abc and molmoact2 the drawn
  silhouette sits on the real robot (both checks find shifts under 5 px) while the clicked
  fingertip is 20–35 px off. The rest of the error is in the end effector: jaw model, TCP depth
  or the opening. No body-silhouette check can see it, and restricting the checks to the
  distal bodies made them noisier, not better.
- *A 2D shift is the wrong model for large errors.* It does not fit a focal error (±10% gives
  14 px of truth but 2–25 px of shift) or a camera 10–20 cm off. The search radius is 35% of
  the width, so errors beyond it read as random shifts.
- *Wrist cameras.* The drawn gripper stays in place in the image. Where the real gripper
  differs from the description (YAM, OmniPicker), the outline matches nothing, and the motion
  check rarely finds still pairs. Wrist rows give AUC ~0.6, so `r4r check` gives no shift
  estimate for wrists.
- *Corrections do not hold.* Applying the proposed shift lowers the median click error a
  little on scene cameras (18.2 → 16.8 px, motion), but makes a quarter of them worse by more
  than 5 px. It is never applied.

**State/video mismatch (sync) is green and integrated.** Static views separate cleanly, and
moving heads are weaker. The lowest in-sync scores are not noise:
- g2-cohort-01 10102 and 26517 are the cart episodes of problem 8 below, with the arms
  drifting off over time. Their ρ of −0.21 and −0.08 says their state does not drive their
  video: a record problem, not a camera.
- realsource-world 20401 has its per-episode hand record wrong (above).
- Not read yet: g2-cohort-02 1050 and airoa-moma-5k 844104 (both 0.08).
- One sim false positive, arx-lift-2 79000 (0.17).

`r4r check` writes `checks.parquet` beside the shards, and `r4r merge` copies it into
`meta/episodes` (`r4r/*` columns, `r4r/record`) (`checks`: `sync_rho`, `sync_flagged`, per camera `sync_rho`, `error_px`). The
fit check of `r4r reconstruct` is unchanged: the image checks decode 32 frames per camera, and
on the fast route (13–40 ms, no video) that would be most of the cost.

## Per-setup static cameras from silhouettes (2026-11-16)

`r4r silhouette` ([architecture](architecture.md#per-setup-static-cameras-from-the-robots-silhouette-r4r-silhouette))
was piloted on three datasets whose static camera is re-placed per setup. Every setup with
existing clicks was fitted: 4 episodes fit, 2 score, and none of them is a click episode. The
clicks are held out and never enter the fit. Scripts and results are in
`/e/scratch/reformo/blanchon1/r4r-cache/onboarding/silhouette/` (`batch.py`, `rescore.py`,
`flag.py`, `*_sam*.json`).

**Piper gripper: no change.** The Piper finger meshes end at 0.1358 m along link6 z, the
`piper` preset's TCP. A camera fitted to the clicks, together with a tip extension along the
approach axis, gives −2.8 cm (lane02 clean_blackboard, 32 clicks), −1.0 cm (lane103, 39) and
+0.4 cm (5b28 Piper, 25). The extension makes held-out clicks worse each time. The +5 to +6 cm
in "Still open" above is the `score` best shift taken on wrong cameras: it drifts wherever the
camera is wrong. The SAM masks agree (`tipmask.py`). On setups whose fitted camera passed the
clicks, the share of points on the robot mask along the approach axis from the mesh
fingertips:
- 5b28 (8 stations, 38 arm-frames): 1.00 at 0 cm, 0.92 at +1, 0.71 at +2, 0.37 at +3, 0.16 at +5.
- lane02 (6 setups): 0.79 at +1, 0.55 at +2, 0.32 at +5 (held erasers and cables make the tail).

With the 5 px mask dilation, the real fingers end within ~1-2 cm of the model's. No base plate
or cable carrier is missing in these views. The Cobot Magic's loose cables are in the masks
and cost at most 1 each in the bounded loss.

**Masks.** Background subtraction (median background, exposure-normalised CIELAB distance)
made fits worse on two pilots:
- aloha: moved bags and towels fill the change mask, 41 → 92 px.
- 5b28 whiteboard stations: writing and lighting dominate, 55 → 69 px.

It was clean only on a white board with a black arm (clean_blackboard, 38 → 22.5 px). SAM 3
("robot arm", bf16) gives clean robot masks, cables included, on all three pilots.

Clicks are scored against the nearer drawn fingertip of either arm. The clicks converted from
the verify sets carry the arm of the drawn target. With a wrong camera, the clicker often
clicked the other arm. Example: 5b28 auto-13355, labelled right: 326 px to the right tips, 11 px
to the left ones, with the camera within 4 cm / 6° of its seed.

| dataset (camera) | setups | clicks | before median | after median (p90) | setups passing IoU ≥ 0.5 | their clicks after | flagged setups' clicks |
|---|---|---|---|---|---|---|---|
| robocoin lane02 (cam_high_rgb, setups from `r4r stations --per-camera`) | 28 | 73 | 43.5 | 22.9 (80) | 18 | 21.3 px (n 52) | 32.4 px |
| robomind2 agilex-5b28 Piper (camera_front, detector stations) | 20 | 36 | 45.9 | 19.3 (51) | 17 | 19.2 px (n 32) | 44.4 px |
| openneodata aloha (third_view, setups from `r4r stations --per-camera`) | 7 | 7 | 30.2 (start; 54.9 light per episode) | 57.3 (125) | 1 | 7.8 px (n 1) | 63.1 px |

"Before" is the written camera: lane02 the two station rigs, 5b28 the dataset's
rides-on-robot pose, aloha its third-view start. That table is the evaluation run
(`batch.py`). The cameras written into the priors come from `r4r silhouette --write`. It
samples its own episodes and adds the arm gate (passes need IoU ≥ 0.5, precision ≥ 0.7, and
two arms seen or one arm spread over ≥ 0.25 of the diagonal). Per setup, with the
median click error over the setup's clicks:

| dataset | setups | clicks median | setups ≤ 15 px | ≤ 25 px | > 40 px | passing setups: clicks median, ≤ 15 / > 40 | flagged setups' clicks |
|---|---|---|---|---|---|---|---|
| lane02 | 28 | 30.2 px (n 73) | 3 | 10 | 12 | 16: 29.9 px, 3 / 6 | 32.7 px |
| 5b28 Piper | 17 (3 rig stations keep their rig camera) | 20.7 px (n 31) | 4 | 11 | 4 | 12: 20.7 px, 3 / 1 | 46.4 px |
| aloha | 7 | 59.4 px (n 7) | 2 | 2 | 5 | 2: 8.4 and 71.6 px | 59.4 px |

- **One sample is not enough on lane02.** The same setups fit from another sample of episodes
  move by up to 40 px: auto-1950 goes from 5.2 px (evaluation run) to 35.4 px (CLI run), and
  auto-5142 from 14.0 to 47.3. Detector setups smaller than a source repo still mix
  placements: the camera moves within a run, and both runs fit their own episodes (IoU
  0.5-0.6). Per-setup accuracy is bounded by how well the setup is defined.
- **The arm gate** catches 5b28 auto-2534 (one arm, 226 px at IoU 0.60) and auto-8697. It
  also flags auto-2493 and auto-17353 (14 and 19 px).
- **A second score from image edges does not help.** The edge chamfer's best 2D shift of the
  drawn outline (`r4r.checks.edges`) was tried as a second score:
  - 5b28: 30-90 px on the good setups (cluttered scenes).
  - lane02: 1.6-5 px on three bad setups (auto-5201 72 px, auto-4235 66 px, auto-7989 128 px).

  This matches the checks' own finding that the edge estimate is reported, not flagged. Not
  adopted.
- **Focal.** It is held at the rigs' value (lane02 461/463 px, 5b28 419 px). Freed per setup,
  it scatters 444-552 px (lane02) and 359-555 px (5b28) with no gain on clicks (labelled arm:
  lane02 26.6 vs 22.9 px held, 5b28 23.2 vs 22.4). The ~20 px floor is not a focal pattern.

- **The bar of ~15 px is not met.** On lane02 and 5b28, the median halves (to ~20 px). The
  overlays put both arms on the real ones in most fit and held-out frames
  (lane02 auto-7989, 5b28 auto-13355, aloha auto-4739 read).
- What is left:
  - Single clicks at the image edge, where an arm only enters the view (lane02 8000: 125 px).
  - Setups that mix placements: the detector and the source repos both merge them (aloha
    auto-4739, lane02 banana).
  - The meshes are thinner than the real arms. Cables hanging from the arms are in the SAM
    masks.
- **Low IoU means a wrong camera.** Every setup under 0.3 IoU is off by 72-260 px.
- **High IoU doesn't prove a right camera.** It misses 5 of 7 bad 5b28 setups and 5 of 11 on
  lane02. Example: auto-2534, IoU 0.60, 226 px, 26 cm from the seed, where only one arm is in
  view. A camera fitted to one visible arm can place the other arm off-image unchallenged.
  The prior on the departure from the seed (0.3 m / 20°) reduces this. On 5b28, where most
  stations share one pose, the fits land 1-7 cm from it.
- **aloha** is not solved. It has 7 single clicks. Its setups are close-ups where the arms
  fill half the image, the focal is unknown (500 px held), and several detector setups hold
  more than one placement.
- **Cost per setup.** GPU: ~1.3 s for the 18 SAM frames (GH200, bf16), plus ~10 s to load the
  model once per job. CPU: 1-8 s to load episodes and 10-50 s to fit (6 threads, on a login
  node at load ~180). No video is decoded beyond the 18 frames.


### Hollow silhouette render fixed (2026-11-18): no pose changes, IoU +0.000-0.014, no gate flips
`rago.silhouette.render` filled all of a geom's triangles in one `cv2.fillPoly` call, which fills
by parity: where a closed mesh's front and back faces overlap they cancel (the overlay had the same
bug: PrimeBot's grippers drawn as outlines). Now one `fillConvexPoly` per triangle (test
`test_render_fills_closed_meshes`).
- **Poses cannot change.** `render` only draws the robot for the held-out score (`scored`: IoU and
  its `pass_iou` gate); the fit uses surface points against mask distance transforms. Checked by
  re-fitting one setup with both renderers (openneodata arx5 `auto-12718`, SAM masks,
  `--free-body right_base_link`, same 4 + 2 episodes): camera, focal and right-base correction
  identical to the last digit, IoU 0.646 → 0.649, precision 0.957 both. Fresh-click scores are
  therefore unchanged. The descriptions behind these datasets have no primitive geoms, so the
  earlier primitive fix (`8cdb782`) did not move their surface points either.
- **Score on the written cameras** (written pose, the record's fit + held episodes, same masks for
  both renderers; background masks where the SAM masks were not found, so their absolute IoU is
  not the written one):

| dataset | setup | masks | IoU old → fixed | precision | gate |
|---|---|---|---|---|---|
| molmoact2-yam | auto-5468 (lowest written IoU) | SAM | 0.549 → 0.550 | 0.714 | pass → pass |
| molmoact2-yam | auto-0 | SAM | 0.610 → 0.611 | 0.714 | pass → pass |
| openneodata arx5 | auto-12718 | SAM | 0.644 → 0.645 | 0.955 | pass → pass |
| FineART | cam_high-ep0 | SAM | 0.617 → 0.631 | 0.905 | pass → pass |
| Kai0 task_a--base | c0-f000 (written 0.509) | SAM | 0.511 → 0.511 | 0.710 | pass → pass |
| xvla-soft-fold | s0702 | background | 0.333 → 0.333 | 0.974 | (not the written masks) |
| robomind2 dual-franka | camera_right-s08 | background | 0.379 → 0.387 | 0.855 | (not the written masks) |
| robocoin lane104 | auto-5995 (flagged, written 0.497) | SAM | 0.456 → 0.457 | 0.919 | fail → fail |
| robocoin lane104 | auto-1921 (flagged, written 0.496) | SAM | 0.489 → 0.489 | 0.829 | fail → fail |

- Drawn pixels before the 5 × 5 closing grow 1-4 % on detailed meshes (+57 % on dual-franka's box
  rig, whose boxes were hollow); after the closing `scored` applies, under 1 % (dual-franka 12 %).
  The closing hid most of the bug.
- **Gate flips:** the largest change is +0.014, so only setups within ~0.015 below `pass_iou` 0.5
  and flagged on IoU alone could flip: Kai0 task_a--base `c0-f222` (0.498; data not local) and
  aloha `third_view-auto-5922` (0.495, not re-scored), besides the two lane104 setups above (they
  stay flagged). No passing setup can fail: IoU only rose.
- **Recommendation:** keep the written priors; no refit is needed for poses. Re-score (not refit)
  Kai0 `c0-f222` and aloha `third_view-auto-5922` when their data is local; they are the only
  candidates to change verdict. Archive: `archives/silhouette-fill-2026-11-18.tar`.

### Mixed placements and run-to-run spread (2026-11-17)

Every clicked setup was fitted again from 12 sampled episodes. Per setup (`split.py`,
`agree.py` in the scratch folder):
- two fits on disjoint halves of 6 episodes each, and their disagreement ΔAB;
- the pooled camera on all 12;
- each episode (the click episodes included) refined alone from the pooled camera;
- those per-episode cameras clustered at 3 cm / 2°;
- the geometric background shift between episodes (`r4r.data.placements`).

Clicks are scored against either arm.

| | lane02 (28 setups, 73 clicks) | 5b28 Piper (19 setups, 35 clicks) |
|---|---|---|
| pooled camera, 12 episodes: clicks median | 29.9 px (6 episodes: 30.2) | 19.8 px (6 episodes: 20.7) |
| setups ≤ 15 / ≤ 25 / > 40 px | 5 / 9 / 12 | 5 / 13 / 2 |
| click episode's own camera / its cluster's camera | 30.9 / 30.4 px | 17.7 / 16.2 px |
| ΔAB, typical (good setups) | 1.7-3.8 cm, 1-4.6° | 1.1-2.5 cm, 1.6-3.8° |
| setups with ΔAB ≤ 2 cm and 1.5° | 1 (18 px) | 1 (44 px) |
| AUC vs bad setups (median click > 25 px): ΔAB / per-episode scatter / background shift / IoU | 0.72 / **0.85** / 0.47 / 0.43 | 0.54 / **0.65** / 0.63 / 0.43 |

- **More episodes don't help.** 12 episodes instead of 6 leave the medians where they were.
  Each half's camera moves 2-5 cm with its sample even on setups whose clicks are at 10 px. So
  the fit's own spread is about the size of the placement changes to detect, and "two disjoint
  samples agree within 2 cm / 1.5°" ships 1 setup per dataset.
- **Splitting doesn't help either.** One episode's camera (3 frames) scatters 2-5 cm around
  the setup's. Its clusters are mostly singletons, and the click episodes' own or cluster
  cameras are no better than the pooled one on lane02. On 5b28 they are slightly better
  (16-18 vs 20 px): some stations mix placements there, but not enough to fix with this noise.
- **lane02 has no background texture.** The geometric background shift finds no matches on
  most of its white-board scenes, so it can't split or check them.
- **The per-episode scatter is the best quality flag.** It is now the CLI's gate
  (`pass_scatter` 3 cm). At 3 cm, lane02 keeps 7 of 28 setups at 16.1 px (n 24), with 2 over
  40 px. IoU (AUC 0.43) and halves agreement do worse.
- **What limits accuracy is the fit itself.** The thin mesh against the real arm with its
  cables and the 3 frames per episode bound it, not the setup definition.

**aloha focal.** There is no recorded source. Upstream OpenNeoData aloha videos are 640×480
(the delivery resizes uniformly to 512×384, no aspect change), and the repository holds no
calibration file. A shared-focal scan over four setups (380-700 px, every setup refitted)
moves the summed silhouette loss by only 2.12-2.17, so silhouettes don't measure it.

A rig on setup auto-5383 (episodes 5383 5473 5518 5608, stride 10, focal free ±30 %, pose
±10 cm / 10° about its silhouette camera, no picks; `rig/aloha_5383.log`) gives a focal of
335 px:
- median 1.18 px, 96 % inliers;
- but the wrist focals drift to 291-311 px (250 held elsewhere), and its two groups disagree
  on the right base by 12 cm / 5°.

The free-pose rigs on sessions 1000-1002 gave 335-353 px with wrist focals equally off.

### Setups rewritten with the scatter gate (2026-11-17)

`r4r silhouette --write` (10 episodes, 2 held, the 3 cm scatter gate) was run again on every
clicked setup. Per-setup medians against the held-out clicks (`g_*.log`, `g_*.score`;
`gauc.py` for the AUC of each check, bad: median click > 25 px):

| dataset | setups | clicks median (before: CLI run of 2026-11-16) | passing setups: clicks median, ≤ 15 / > 40 px | flagged setups' clicks | AUC scatter / IoU / precision |
|---|---|---|---|---|---|
| lane02 | 28 | 25.4 px, n 73 (30.2) | 2: **12.8 px** (n 7), 2 / 0 | 30.8 px | **0.87** / 0.54 / 0.66 |
| 5b28 Piper (silhouette setups; 3 rig/station cameras restored) | 17 | 19.5 px, n 31 (20.7) | 5: **12.6 px** (n 13), 3 / 0 | 23.9 px | **0.85** / 0.70 / 0.27 |
| aloha (focal 500) | 7 | 53.7 px, n 7 (59.4) | 0 | 53.7 px | 0.83 / 0.83 / 0.58 (4 bad of 7) |

- **The gate passes few setups, and those are at the bar.** On lane02, the four setups at ≤ 3.1 cm
  scatter are all at ≤ 15 px. Between 3.4 and 4 cm, 5-69 px are mixed.
- On 5b28, auto-9027 (a station camera from auto-6505, not a silhouette fit) is at 52 px. When
  refitted, it passed with two arms seen over only 0.11 of the diagonal. In the overlay
  (episode 9100), the drawn gripper sits ~50 px up-left of the real one in the one moment the
  arm is in view.
- **aloha: the rig's focal doesn't help.** The same masks at 335 px give 77.0 px against 53.7
  at 500 px (one click per setup). Every setup is flagged at either focal (scatter 2.4-14 cm, or
  precision 0.66 on auto-5383), and 500 px is written. aloha stays unsolved. In its third
  view the arms enter only at the corners (episode 5500), so the camera is weakly pinned.
- **Overlays read** (`r4r preview`, 3-4 moments): lane02 3900 (passing auto-3886) has both
  arms on the real ones. lane02 8000 (flagged auto-7989, 116 px) has the arms close at
  mid-episode, and its error comes from clicks at the image edge. 5b28 17817 (passing
  auto-17757): the arm is in view only at the right edge, on the real one.
- A pooled DINO term was tried next (below).

### Joint fits, the Piper gripper and the firmware joint zero (2026-11-17)

Scripts in the scratch folder: `joint.py`, `sel8.py`, `scatter8.py`, `jsum.py`, `s8sum.py`
(fits); `gripcmp.py`, `gripscan.py` (wrist fingers); `eefl02.py`, `fwclass.py`, `fwwrite.py`
(joint zero); `mauc.py`, `mapply.py` (DINO). All on the clicked setups (lane02 28, 5b28 19-21).

**Joint fit per setup.** The CLI already fits one camera to all masked frames of all sampled
episodes under a bounded loss. Three variants were tried on 12 episodes per setup, with halves
of 6 for the leave-half-out agreement ΔAB:

| | lane02 ΔAB median | within 2 cm & 1.5° | pooled clicks | 5b28 ΔAB | within | pooled clicks |
|---|---|---|---|---|---|---|
| 3 frames per episode (as now) | 3.7 cm / 3.4° | 2 | 26.2 px | 2.4 cm / 2.8° | 3 | 20.0 px |
| 3 frames, frames trimmed by IoU (drop under max(q25, median − 0.15), refine; 2 rounds) | 5.7 cm / 5.5° | 2 | 24.3 px | 3.2 cm / 4.8° | 1 | 17.0 px |
| 8 frames per episode (new SAM masks) | 2.7 cm / 2.8° | 6 | 23.6 px | 2.2 cm / 1.9° | 6 | 19.2 px |

- **Trimming** loosens the halves (ΔAB grows on 21 of 28 and 18 of 19 setups) but the pooled camera gains 2-3 px.
- **8 frames per episode** tighten the halves and gain 1-3 px. As a gate, though, ΔAB stays
  weak (AUC 0.59 / 0.71).
- **The per-episode scatter recomputed from 8 frames** is no smaller and no better as a gate:
  AUC 0.82 vs 0.84 (lane02), 0.61 vs 0.66 (5b28). At 3 cm it passes 7 lane02 setups at
  16.4 px and 9 5b28 setups at 17.4 px, each with one over 40 px: a looser gate, not a better one.
- So the 2-5 cm scatter is not single-episode noise. Per episode, the silhouette leaves the
  camera loose: depth trades with rotation when the arms cover a small part of the image.
- Not adopted.

**Piper gripper: the opening was drawn too small.** The wrist cameras see their own fingers
(black). Per frame (4 per episode, spanning the recorded opening, 5-6 episodes per camera), a
dark-pixel finger mask (grey < 50; SAM 3 found no gripper or finger at any prompt here) was
compared with each drawn finger while its joint was scanned over 0-0.07 m:

| wrist camera | slope of seen vs recorded opening (per finger) | mapped | IoU at the mapped opening, open frames: 0.035 → 0.047 |
|---|---|---|---|
| lane02 left | 0.065 × grip (0.7 scale) | 0.05 | 0.50 → 0.66 |
| lane02 right | 0.064 × grip | 0.05 | 0.57 → 0.77 |
| 5b28 left | 0.61 × grip (m) | 0.5 | 0.55 → 0.76 |
| 5b28 right | 0.55 × grip | 0.5 | 0.69 → 0.61 |

- Closed fingers agree within a few mm.
- With only the finger joint scanned, IoU reaches 0.85-0.93: a focal or distance error
  would scale the whole finger, not only the gap.
- Three of four cameras show the real fingers opening ~1.35× the drawn ones (5b28 right:
  1.1×), across two wrist focals (308 and 390 px). Kai0's Piper records openings up to 0.1 m.
- The mapping is now 0 → 0.047 m per finger at the recorded maximum (0.7 on lane02, 0.07 m on
  5b28), was 0.035 (the description's limit).
- On the static camera's held-out clicks it is neutral (±2 px): the clicks take the nearer
  of the two fingers.

**Piper firmware joint zero (the xvla finding).** lane02 records each arm's end-effector
position in its state (in the arm's base frame).
- 21,992 of 32,516 arm-episodes follow firmware S-V1.6-3's zero (j2 +2.04°, j3 −2.04°):
  FK of link6 is 10 mm off as delivered and 0.1 mm off with the offset.
- 10,000 follow the old zero, and 524 neither: their arms are mixed within the episode.
- Per episode and arm, the matching offset is now in the episodes table (`offset.left_joint2`
  …; 11,655 left and 10,370 right firmware episodes of 16,258). The recorded eef then matches
  FK to 0.1-0.3 mm (p90 0.4 mm) on 12 check episodes.
- 5b28's `eef_pose` is a constant placeholder. Its held-out clicks with the silhouette cameras
  (fitted under the old zero) improve with the firmware zero: 17.8 → 16.1 px (n 31; passing
  setups 13.3 → 11.3). It is written at the dataset level (Piper; the ARX group keeps its own
  `kinematics`).
- lane02's clicks with its old cameras, before the refit: 27.0 → 27.7 px. The cameras had
  absorbed the old zero, so the refit decides.

**Refit with both fixes.** `r4r silhouette --write`, same masks (`fw_*.log`, `fw_*.score`;
clicks with the episode's kinematics, `KIN=1` in `clk.py`):

| dataset | setups | clicks median (scatter-gate run) | passing: setups, clicks median, ≤ 15 / > 40 px | flagged | AUC scatter / IoU |
|---|---|---|---|---|---|
| lane02 | 28 | 28.0 px (25.4) | 8, 19.9 px (n 25), 1 / 1 (was 2, 12.8 px) | 39.5 px | 0.78 / 0.62 |
| 5b28 Piper | 17 | **16.8 px** (19.5) | 5, 15.2 px (n 11), 3 / 0 (was 5, 12.6 px) | 19.1 px | 0.62 / 0.64 |

- 5b28 gains 2.7 px overall.
- lane02 passes 4× more setups, but they are worse. The overall shift (+2.6 px) is within the
  run-to-run spread of a setup's fit (up to 40 px between samples, above).
- The kinematics are measured and written: the eef residual drops from 10 to 0.1 mm, and the
  finger gap is seen in the wrist images. The cameras are rewritten to match them.
- The passing share is still set by how loosely silhouettes pin a camera, not by the arm model.

**Pooled DINO part offsets (`r4r mount`, report only).** Bodies `link6 link7 link8`, 24
episodes per setup (click episodes held out).
- lane02: 17 setups with the parts in view, 9 with halves within 1°.
  - The rotation magnitude flags bad setups at AUC 0.68, against 0.95 for the scatter on the
    same 17 setups. It adds nothing on top of the scatter gate.
  - Applied as a correction it is mixed (28.0 → 30.7 px). It fixes auto-5201 (58.8 → 27.4)
    and auto-1752 (43 → 13), but worsens auto-3886 (14.8 → 22.4) and auto-1475 (13 → 25).
  - Its model-bias step assumes the cameras are right on average, which they are not here.
- 5b28: only 1 setup had the parts in view: its front camera rarely shows them.
- `r4r.rago.parts.setup_episodes` dropped every row of an episodes table whose `camera` column
  is all null (5b28). Fixed: such rows hold for every camera.
- Not adopted.

### Two-sample acceptance, fresh clicks and EasyHeC pilots (2026-11-17)

Every silhouette setup is fitted twice with `--mirror`, on two disjoint 10-episode samples (A and
B). A setup is written (held 2 cm / 2°) only if all three hold:
- Both fits pass the gates, or the camera is background-pinned with only a scatter flag.
  Background-pinned means `r4r stations --compare` within 1 px with at least 15 inliers.
- The two fits agree within 2 cm / 1.5°.
- Fresh facing clicks on held-out episodes don't contradict the fit (`clicks make --facing`;
  visible fingertips only).

Every other setup keeps sample A's pose as a start (1 m / 180°), recording `second_sample_apart`
and the reason.

**5b28.** Accepted: auto-12122 (A–B 1.4 cm / 0.6°) and auto-13355 (background-pinned,
0.7 cm / 0.8°).

| Group | Fresh-click median (px) | n |
| --- | --- | --- |
| All setups | 39.3 | 25 |
| Accepted | 10.8 | 1 |
| Both pass, not agreeing | 20.0 | 6 |
| Flagged | 33.5 | 12 |
| Rig/station cameras | 50.8 | 6 |

The rig/station cameras are auto-6505, 9027, 20223 and 20788.

**lane02.** Two setups passed and agreed: auto-2980 (1.0 cm / 1.0°) and auto-3886
(0.5 cm / 0.6°). Only auto-3886 is written.
- auto-3886: 11 px on its fresh click.
- auto-2980: misses its two held-out episodes, 3028 and 3052, by 58 and 29 px. On 3028 the drawn
  tip lies on the wrist, while the click is on the fingertip. It scored 6.6 px on the older
  clicks, so agreement between samples does not guarantee the camera is right.
- All 28 sample-A cameras on fresh facing clicks: median 34.0 px (n 28), flagged 31.3 px.

Fresh facing clicks (arms reaching toward the camera) are much harder than the older clicks:
13 px on the same cameras.

**Scatter split.** The per-episode scatter splits about evenly between the viewing axis and
sideways: 2.3 vs 2.2 cm on 5b28, 2.6 vs 2.7 cm on lane02.

**Fingertip pixel spread.** Median about 11 px. Its AUC against the clicks:

| Dataset | Fingertip pixel spread | Scatter in cm |
| --- | --- | --- |
| 5b28 | 0.77 | 0.59 |
| lane02 | 0.71 | 0.80 |

Neither statistic is a better gate than the other on both datasets.

**Informative frame selection (D-optimal, lane02).** Frames are picked by the logdet of ΣJᵀJ of
the projected mesh points with respect to the 6 camera parameters. The logdet gain over
`spread_frames` has a median of 5.7. Results on 13 common setups, mirrored, two samples each:

| Measure | Joint-space frames | Informative frames |
| --- | --- | --- |
| A–B median | 2.2 cm / 2.0° | 1.3 cm / 1.9° |
| Within 2 cm / 1.5° | 4 | 4 |
| Scatter | 3.4 cm | 3.4 cm |
| IoU | 0.61 | 0.62 |
| Passing fits | 9/26 | 11/26 |
| Click median (n 66) | 13.0 px | 12.9 px |

- Per setup it helps and hurts about equally:
  - auto-11786 goes from 6.7 cm apart to 0.2 cm and passes.
  - auto-1752 goes from 3.9 to 8.7 cm.
  - auto-2980 goes from 1.0 to 2.9 cm.
- Not adopted.

**Per-link SAM 3 box prompts (`Sam3Tracker` with `input_boxes`).** One box per link group. Each
mesh point is fitted to its own link group's mask.

| Run | Union masks | Per-link masks |
| --- | --- | --- |
| lane02 pilot (8 passing setups): A–B | 2.1 cm / 2.3° | 1.4 cm / 1.3° |
| lane02 pilot: within 2 cm / 1.5° | 2/8 | 5/8 |
| lane02 pilot: clicks (n 50) | 13.5 px | 12.4 px |
| 5b28 pilot (5 passing setups): clicks (n 22) | 14.5 px | 13.3 px |
| 5b28 pilot: agreeing setups | 3/5 | 3/5 |
| 5b28 full (14 setups): A–B | 1.5 cm / 2.0° | 1.7 cm / 2.4° |
| 5b28 full: within 2 cm / 1.5° | 4/14 | 2/14 |
| 5b28 full: scatter | 3.2 cm | 3.2 cm |
| 5b28 full: clicks (n 50) | 19.4 px | 16.5 px |

- The 5b28 full run covers 14 setups that had masks in both samples.
- The per-link loss lowers the click error a little but loosens agreement, so it would accept
  fewer setups. Not adopted.

## Facing-frame re-check of passing datasets (2026-11-17, evening)

robocoin lane02 and robomind2 5b28 fell from about 13 px on their earlier clicks to 34-39 px on
fresh `clicks make --facing` clicks: frames where the fingertips point most towards the camera,
usually while an arm reaches. This section checks whether the other passing datasets hold on the
same kind of frame.

**Procedure** (`/e/project1/reformo/blanchon1/archives/facing-recheck-2026-11-17.tar`):
- Fresh episodes, never used by a fit, rig or click set, scored against main's priors (7f934a5).
- Clicked blind on the head or scene view, visible tips only.
- Each target's other arm in the same frame was added (`clicks redraw`). In many facing frames
  the target's tips are buried in cloth or an object, while the other arm's open fingers face the
  camera.
- Errors are at 512 px width. The verdict uses the facing arm.
- FineART's stations were skipped: they were already checked with `--facing` (19 clicks, 5.9 px).

| dataset | h | earlier | facing arm: n / median / p90 / > 30 px | other arm: n / median | verdict |
|---|---|---|---|---|---|
| PrimeBot (AgiBot X2W) head | 531 | 7.5 (28) | 10 / **23.4** / 34.7 / 20 % | 17 / 8.2 | **fails** while reaching (left arm worse) |
| agibot-world g2-cohort-01 | 516 | 8.7 top_head (33) | 14 / **8.2** / 14.9 / 0 % | 10 / 8.0 | passes |
| galaxea-open-world r1-lite | 484 | 13.7 (34), p90 34 | 14 / **15.2** / 22.4 / 7 % | 4 / 18.0 | borderline (0.2 px over; lower p90) |
| SharpaDex | 300 | 5.2 (12) | 36 / **6.7** / 18.2 / 0 % | 36 / 6.3 | passes |
| RoboBrain-X0 R1 Lite | 175 | ~14 (23) | 5 / 12.7 / 23.8 / 0 % | — | open (n 5) |
| robocoin Kuavo lane100 | 103 | 13.0-13.7 | 12 / **18.4** / 35.7 / 25 % (fingertip scorer) | 3 / 18.0 | **fails** (moderate) |
| trex (Dexmate Vega) head | 51 | 8.2 (10) | 8 / **7.0** / 7.4 / 0 % | 12 / 3.0 | passes |
| xvla-soft-fold cam_high | 26 | 13.7 (14) | 7 / **26.4** / 62.0 / 43 % | 6 / 17.2 | **fails** (left arm lifting cloth ~49 px) |

**Patterns.**
- *The failures are arm errors, not cameras.* On PrimeBot and xvla, one arm is off while it
  reaches or lifts: the left arm in both. The same camera is within 2-11 px on the other arm or at
  rest. Kuavo lane100 also draws its left hands to the right.
- *No depth error.* The best shift along the approach axis is about 0 everywhere except Kuavo,
  whose facing scorer uses the palm.
- *What passes.* SharpaDex (vendor calibration), G2 and trex hold on facing frames, with the
  facing arm no worse than the other arm.
- *Reading the old clicks.* Earlier sets mostly clicked frames with the gripper in plain view,
  often near rest, so they under-sample reaching poses.

The per-dataset details are in each record. Crops, clicks and scores are in
`/e/project1/reformo/blanchon1/archives/facing-recheck-2026-11-17.tar`.

### Facing-frame re-check, second batch (2026-11-18)

The passing datasets never checked on facing frames, in hours order. Per dataset: fresh episodes
by `clicks sample` (seed 1118), excluding every episode of an earlier click set; reconstructed
with main's priors (a9a9c0b, `--uncalibrated nan`); `clicks make --facing`, scene view only (G2:
top_head, `--views 3`); read blind with `r4r.viz.reader` (`pass1` full frame, `pass2` zoom,
nothing drawn), then the check pass (`check`, ok / moved / off / skip). A blind reader can name
a visible tip but not always its arm, so each checked click is scored against both arms at that
frame and the nearer one is kept (`experiments/status/facing_score.py`; the own-arm median is
listed beside it). **Superseded by the arm-identity pass below: the verdicts now use the own arm.** Errors at 512 px wide. Archive: `/e/project1/reformo/blanchon1/archives/facing-recheck-2-2026-11-18.tar`.

| dataset | h | earlier | targets read / checked (ok, moved, skip) | nearer arm: n / median / p90 / > 30 px | own arm median | verdict |
|---|---|---|---|---|---|---|
| realsource-world (head) | 341 | 14.0 (27) | 11 / 6, 3, 5 | 9 / **11.5** / 38.1 / 11 % | 27.5 (4 of 9 clicks were on the other arm) | **holds** |
| agibot-world g2-cohort-02 (top_head) | 198 | 8.3 (10) | 7 / 3, 2, 10 | 5 / **17.0** / 32.8 / 20 % | 17.0 | **not confirmed** (n 5: most facing tips hidden in top_head) |
| open-x-embodiment language-table | 196 | 9.3 (12) | 15 / 13, 2, 0 | 15 / **7.1** / 24.6 / 7 % | 7.1 | **holds** |
| rw-rl r1lite, 5 datasets pooled (camera_top) | 165 | 14.1 (10, pooled) | 7 / 7, 0, 5 | 7 / **10.9** / 19.3 / 0 % | 10.9 | **holds, thin** (1-3 per dataset) |
| dreamdojo-gr1 whole-body (ego) | 88 | 15.0 (10) | 13 / 7, 4, 4 | 11 / **19.9** / 40.0 / 27 % | 19.9 | **fails** (close) |
| robocoin lane103 (cam_head_rgb) | 62 | 15.0 (7) | 14 / 6, 1, 8 | 7 / **31.2** / 38.4 / 57 % | 31.2 | **fails** |
| robomind agilex-real (camera_front) | 59 | 12.8 (10) | 12 / 9, 0, 6 | 9 / **13.1** / 33.6 / 22 % | 19.9 | **holds, borderline** (n 9) |

- *Holds:* language-table (clean, n 15), realsource-world and agilex-real (with long tails: 1 of
  9 and 2 of 9 clicks over 30 px), the r1lite datasets on a thin pooled set.
- *Fails:* lane103 (every right-arm click 22-41 px off on a reaching gripper; the older 7 clicks were
  near rest) and dreamdojo whole-body (3 of 11 over 30 px, the hands reaching across the table).
- *Unresolved:* g2-cohort-02; its top_head rarely shows a facing tip unoccluded. Its 8.3 px rests on
  an older set of 10 clicks on 5 episodes.

**Arm identity and own-arm re-score (2026-11-18).** Scoring against the nearer of the two drawn
arms can hide an error: a click on the left tip scores well when the drawn right tip happens to
lie near it. A separate blind pass names the arm (`r4r.viz.reader identity`): the whole frame,
only the checked click circled, a numbered caption (the target's arm label hidden); the reader
names the robot's own left or right by following the arm towards its base, `skip` when unsure.
`facing_score.py` now scores each click on the arm it was seen on and drops clicks of unknown
identity; the nearer arm is a diagnostic only.

| dataset | identified / clicks | seen on the target's arm | own arm: n / median / p90 / > 30 px | nearest (diagnostic) | verdict |
|---|---|---|---|---|---|
| realsource-world | 9 / 9 | 6 | 9 / **11.5** / 38.1 / 11 % | 11.5 | holds (unchanged) |
| robomind agilex-real | 7 / 9 (2 skipped: one gripper in view, arm base out of frame) | 6 | 7 / **8.6** / 21.6 / 0 % | 13.1 (n 9) | holds, thin (n 7) |
| rw-rl r1lite, pooled | 7 / 7 | 7 | 7 / **10.9** / 19.3 / 0 % | 10.9 | holds, thin (unchanged) |
| language-table | single arm | — | 15 / **7.1** / 24.6 / 7 % | 7.1 | holds (unchanged) |

- On every identified click the arm seen is the arm the nearer-arm scorer picked: nearest-arm
  hid no error on these sets. realsource's "own-arm 27.5 px" above was the error against the
  target's label, not the arm the click is on (the reader clicked the other arm's facing tip on 3
  of 9 targets).
- agilex-real's two dropped clicks are the two worst (32.7, 37.5 px nearest): with them unknown the
  own-arm median is 8.6 px on 7, but the tail is not resolved. Kept as passing, thin sample.

**Thin passes topped up (2026-11-18).** A third batch of never-used episodes (seed 2118, plus
3118 for r1lite) under the same protocol: `--facing` scene targets, a blind full-frame read
(pass 1 and 2), a check pass, a blind arm-identity pass, own-arm score (`facing_score.py`). Pooled
with the second batch:

| dataset | new: targets / read / checked (ok, moved) | new own arm: n / median | pooled own arm: n / median / p90 / > 30 px | verdict |
|---|---|---|---|---|
| realsource-world (head) | 14 / 9 / 9 (6, 3) | 9 / 9.1 | 18 / **10.2** / 65.5 / 17 % | **passes** |
| robomind agilex-real (camera_front) | 15 / 10 / 9 (9, 0) | 9 / 13.0 | 16 / **12.7** / 31.5 / 19 % | **passes** |
| rw-rl r1lite, pooled | 27 / 14 / 14 (13, 1) | 14 / 15.0 | 21 / **13.5** / 28.4 / 10 % | **close** (per camera below) |
| — camera_top (left head eye) | | | 13 / **12.5** | passes |
| — camera_top_right (right head eye) | | | 8 / **22.4** (4 of 8 > 25 px) | fails |

- realsource: 3 of 18 clicks are 59-116 px off (episodes 2835, 19635 and one of the second batch);
  the rest are 3-18 px. The tail is per episode, not per station.
- agilex-real: the third batch alone is 13.0 px (n 9), close to the second's 8.6 (n 7); every click
  identified, two read on the other arm than the target's.
- r1lite: no draw has given a readable click from shelf-restock-from-cart (5 episodes tried). The
  right head eye was clicked on the right arm only; its 18-35 px errors point at its pose, not the
  arm.

**g2-cohort-02: other moments (2026-11-18).** top_head rarely shows an unoccluded facing tip, so
10 never-used episodes were drawn with a new target mode, `clicks make --fast` (the frame where
the gripper moves fastest, which also exposes a time offset), on all three head views and the
hand views (`--views 3`), 40 targets. Validation kind `fast`.

| view | read / checked | own arm (px) |
|---|---|---|
| top_head, fastest frame | 4 / 4 | 10.5, 18.3, 20.3, **89.5** (median 19.3) |
| top_head, facing (second batch) | 5 / 5 | 3.9, 9.9, 17.0, 22.4, 39.8 (median 17.0) |
| hand views (other arm) | 2 / 2 | 43.6, 45.3 (44.5 on n 2 earlier) |
| head fisheyes | 1 / 1, arm unknown | dropped (64.0 nearest) |

- top_head pooled over facing and fastest frames: **18.3 px** (n 9, p90 49.7): close, not passing.
  The 89.5 px click is the fastest frame of a mobile supermarket episode (2077).
- The hand views fail at ~44 px on every click so far (n 4).
- The head fisheyes at speed were unreadable (31 of 40 targets null in pass 1 or 2, mostly
  fisheyes and blurred hand views).


**PrimeBot follow-up (2026-11-17/18).** Details in `priors/onboarding/agibot__x2w.md`.
- **Excluded as causes:**
  - the description: the recorded gripper pose is the controller's FK, matched to 0.02 mm by
    `r4r fkcheck` in a frame below the waist;
  - constant joint zeros, gear scales and gravity sag fitted to clicks;
  - a lag or per-frame jitter: windowed offsets on every local episode are all in sync at 0 s;
  - per-unit silhouette fits: they fail the IoU and agreement gates, and the masks push the arm
    bases outward on every unit.
- **Written:** per-unit corrections fitted from checked clicks (`r4r.viz.reader`), head mount or
  arm bases per `robot_id`, for 6 of 9 units (about 392 h).
- **Fresh checked clicks** on other data files: 25.1 → 14.2 px pooled (n 74); 7.6 px on the
  written units.
- **Still open:** the reaching arm stays at about 30 px (n 9), and units 000, 001 and 004 are not
  corrected. Unit 001's error changes between its data files.

## The reaching error across datasets (2026-11-18): no common cause

**Data.** 244 clicks from 13 click sets of the two facing re-check rounds, each scored on its own
reconstruction shard. The second round's clicks are checked (`r4r.viz.reader`); of the first
round's, PrimeBot, G2 and SharpaDex passed the audit.
- Failing: PrimeBot (n 27), xvla (13), dreamdojo whole-body (12), lane103 (8).
- Passing: SharpaDex (72), G2 cohort-01 (24), trex (20), galaxea (18), language-table (15),
  realsource (11), agilex-real (10), g2-cohort-02 (7), r1lite (7).
- Kuavo lane100 is left out: its facing tool draws the palm, not the fingertips.

**Per click** (`feat.py`, px at 512): the error vector (drawn nearest tip − click) and pose
features:
- image radius; camera-frame depth of the TCP;
- TCP speed and peak joint speed; horizontal reach and height of the TCP (a gravity-lever proxy);
- the approach axis's angle to the line of sight;
- the error along and across the gripper's projected approach axis.

**What each candidate predicts, and what the clicks show:**

| candidate | predicts | found | verdict |
|---|---|---|---|
| lens distortion (none of these cameras has a model) | a radial error that grows with image radius | radial component about 0 at every radius on the failing sets (−2.3 / +1.6 / +0.3 px over radius bins, n 60); error vs radius has opposite signs between datasets (+0.6 dreamdojo and lane103, −0.35 PrimeBot, −0.59 xvla) | ruled out as a common cause |
| timing at high speed | error grows with TCP or joint speed | Spearman +0.13 / +0.13 (failing, pooled), signs mixed per dataset; not significant in the fixed-effects fit; PrimeBot's windowed sync is clean | ruled out |
| gravity deflection | error grows with the lever (reach) | Spearman +0.14 pooled, from −0.34 (dreamdojo) to +0.46 (xvla); not significant | not common (xvla only) |
| hand or tool length | error along the projected approach axis, a consistent shift in cm | along-axis TCP shift +1.2 (PrimeBot), −1.2 (xvla), +1.2 (dreamdojo), −0.2 cm (lane103); across-axis error dominates on xvla (6 % of the squared error along the axis) and PrimeBot (33 %) | ruled out |
| motor-side joint state, wrist angles | error tied to joint configuration, not one direction | not separable here: the same direction recurs within a dataset (below) | open |

**What does correlate.**
- *Depth:* in the fixed-effects regression (failing n 60, R² 0.15), closer points have larger
  errors (−5.2 px per SD). Any fixed 3D error grows in pixels as the point nears the camera, so
  this is a magnifier, not a cause.
- *Pointing angle:* the error is larger when the gripper points away from the camera (−4.8 px per
  SD).
- **Within a dataset the error has one direction.** Mean error vector, facing / other arm:
  - xvla: (−15, −20) / (−12, −11) px;
  - lane103: (−7, −11);
  - dreamdojo: (−9, −3).

  The other arm carries the same offset on xvla, so its "reaching" error is mostly a constant
  camera or left-arm-base offset that reaching frames (close and large in the image) magnify.
  PrimeBot's offset varies with the unit instead (above).

**Conclusion.** There is no single common cause. Distortion, timing, tool length and gravity lever
are ruled out as a shared explanation. The failures are per-dataset geometric offsets (a camera or
arm-base pose), made larger by closeness when the arm reaches toward the camera. The next step is
per dataset: a camera or arm-base fit from checked clicks with leave-one-episode-out. That worked
on PrimeBot's units. xvla's constant offset is the clearest candidate.

Archive: `/e/project1/reformo/blanchon1/archives/reaching-cross-2026-11-18.tar` (`feat.py`,
`featall.sh`, `analyze.py`, `axis.py`, `features.jsonl`).

**Per-dataset fits from checked own-arm clicks (2026-11-18).** Camera and/or arm bases, model by
leave-one-episode-out (LOEO), fresh checked facing set never fitted (`genfit.py`; details in the records):

| dataset | calibration clicks | LOEO choice | fresh n | fresh: none → choice | decision |
|---|---|---|---|---|---|
| dreamdojo whole-body (ego) | 30 (23 episodes) | both bases | 26 | 15.9 → 14.7 | not written (7 % gain) |
| robocoin lane103 (cam_head) | 14 (10 right) | right base | 18 | 34.1 → 26.3 | not written (23 % gain, far above the bar) |
| robomind2 agilex-5b28 Piper (camera_front) | 25 (25 episodes) | camera (LOEO tie with camera + bases, the simpler kept) | 38 | 60.3 → 12.5 (end to end) | **written** (79 % gain); close, not passing: p90 83 px, 37 % > 30 px, second draw 17.9 px |

- dreamdojo is at about 15.9 px on checked own-arm clicks.
- lane103 needs a larger calibration set: camera + bases reaches 16.0 on the fresh set, but LOEO on
  14 clicks cannot select it.

**Follow-up (2026-11-18).**
- **lane103**, with 35 calibration clicks (11 left / 24 right): LOEO picks both arm bases, and the
  fresh set goes 34.1 → 16.4 px (n 18, p90 84). **Written**; still just above the bar.
- **xvla**, both arm bases from 29 clicks over the sessions, per-session cam_high held: fresh
  6.0 → 3.3 px (n 21, near rest). **Written.** The lifting left arm (the 13 reaching clicks) only goes
  27.2 → 25.4: it is not a base error, and stays open.
- **Round 3** (frames chosen on purpose: gripper open, tips in view, far from rest or raised):
  - **lane103:** the 127 px dustpan clicks were misreads, on a bracket plate rather than a jaw. Fresh
    on main: **13.1 px** (n 16), under the bar. Camera, base and joint-offset models do not gain on
    the fresh set; nothing more is written.
  - **xvla:** checked clicks on the raised left gripper give **9.4 px** fresh (n 15) on main. The
    "lifting left arm" error came from unchecked first-round clicks; LOEO keeps none.

**xvla re-scored on main after the per-session cam_high fix (9f962ef).** The same 13 facing clicks,
redrawn:
- **Left arm:** 43.8 px reaching (n 4, mean (−26, −31) px), 33.2 px in the other-arm role (n 4,
  (−20, −15)).
- **Right arm:** 15.6 px (n 3) and 4.7 px (n 2).

The constant offset remains on the left arm only, in both roles: a left-arm or left-base error, not a
reaching effect. The fix moved the right side. Clicks of the first round, not re-checked.

**R1 Lite right head eye (2026-11-18).** The thin-pass top-up split the rw-rl r1lite clicks
by camera: camera_top 12.5 px (n 13), camera_top_right 22.4 px (n 8). Checked in three ways.

1. **Source.** No stereo calibration is delivered or published: `info.json` (delivery and
   upstream `MINT-SJTU/RW-RL-Dataset` at 71790b3) lists the two head streams at 1280×720 with no
   intrinsics, serial or camera_info; the README names the streams only. The description places
   the right eye 6.5 cm along the left eye's optical +x, same orientation.
2. **Automatic stereo fit** (`experiments/r1lite_stereo.py`: SIFT matches between the eyes at
   the same frame, RANSAC essential matrix, 6 episodes × 3 frames per dataset). Pooled over the
   five datasets: relative rotation 0.6°, baseline along +x within ~15°, focal ratio 0.99, median
   vertical offset −0.1 px. Per dataset the rotation is 0.1-2.2° and the vertical offset −4.7 to
   +3.2 px (spray, plug about −4.5 px): at most ~5 px, not consistent between datasets, and
   poorly pinned on planar table scenes. Not written to the priors.
3. **Fresh clicks, both eyes on the same frames.** 30 never-used episodes (seed 5118, 6 per
   dataset), `--facing --views 2`, the right-eye target and a camera_top twin at the same frame
   and arm; blind two-pass read, check pass, blind arm identity, own-arm score.

| set | n | median | p90 | > 30 px |
|---|---|---|---|---|
| right eye, fresh | 16 | **14.8** | 22.2 | 0 % |
| left eye, same frames | 11 | 16.0 | 24.3 | 0 % |
| right eye, earlier (batches 2-3) | 8 | 22.4 | 32.2 | 25 % |
| left eye, earlier | 13 | 12.5 | 15.0 | 0 % |
| **all r1lite clicks, both eyes** | **48** | **14.8** | 25.5 | 4 % |

- On 10 frames clicked in both eyes, the right-eye residual minus the left-eye one is
  (+1.2, −4.0) px median: the eyes agree; the error is shared. Triangulating the paired clicks
  puts the real tip 2.2 cm to the right of the drawn one (left-eye frame, median of 10; 1.7 cm
  on the 4 earlier pairs), depth within 0.5 cm.
- The earlier split was confounded by arm: most earlier camera_top_right targets were the right
  arm reaching, most camera_top ones the left arm. Right-arm clicks are ~15-17 px in both eyes.
- Verdict: the right eye's calibration is not the fault; the r1lite datasets **pass, at the bar**
  (14.8 px, n 48: a marginal pass, not a comfortable one). The remaining error is the right arm
  (about 2 cm at the tip).


**LingYu wrists, own and far arm (2026-11-18).** Handed over: 30 targets on 15 fresh episodes of
8 roots (`r4r-tmp-lyw/s11`), each wrist target paired with the camera's own gripper at the same
frame; 32 more on 16 new episodes (seed 12). Read blind on sheets with the full wrist frame beside
the zoom (two passes), check pass, arm identity (all identified clicks on the target's arm).

| role | n | median | p90 | > 30 px |
|---|---|---|---|---|
| far arm | 15 | **14.5** | 38.5 | 20 % |
| — left_color (sees the right arm) | 7 | 24.3 | | |
| — right_color (sees the left arm) | 8 | 11.1 | | |
| own gripper tip | 21 | **24.3** | 40.4 | 43 % |

- The own-tip error is a near-constant offset per camera (right_color (−10, +23) px, left_color
  (+8, −26) px; 8-11 px spread around it), not removed by a shift along the approach axis: the wrist
  mount is off at the tip by ~25 px, although the whole-gripper rig fit is 3 px. The far-arm errors
  have no constant part; they vary by episode.
- **Per-root far-arm correction, automatic** (`experiments/lingyu_wrist_farfit.py`: far gripper PCB by
  colour in the wrist frames, rigid correction about the shoulder per root and arm, wrist camera held;
  train s11 episodes, test held-out s12 episodes). The uncorrected far PCB sits 4-14 px off; 1-18
  blobs per root and arm pass the gate. The corrections lower the training residual and raise the
  held-out one on every root with test blobs (fold_socks right 13.9 → 28.4 px, place_medal right
  9.8 → 16.7, sort_screws right 7.0 → 13.0). **Not written**: under-determined per root.
- Verdict: wrists stay *close* (far arm 14.5 px at the bar on n 15, the own tip off by a constant
  per-camera mount offset). The candidate next step is the wrist mount from own-tip clicks per camera
  (dataset level, not per root), checked on the far arm.

**LingYu wrist mounts from own-tip clicks (2026-11-18).** One mount correction per wrist camera at
dataset level (`experiments/lingyu_wrist_mount.py`), fitted to the 21 checked own-tip clicks of
the s11/s12 sets; variants rotation / translation / both, focal held or free, chosen by
leave-one-episode-out (LOEO) on the own clicks, checked on the far-arm clicks (never fitted).

| variant (tip at the pad centre) | left_color LOEO own / far | right_color LOEO own / far |
|---|---|---|
| none | 24.3 / 24.3 | 25.8 / 11.1 |
| focal only | 27.4 / 27.0 | 24.6 / 15.6 |
| rotation (7°) | 19.0 / 22.9 | 7.7 / 23.2 |
| translation (≈1.3 / 1.2 cm) | 17.1 / 15.5 | 12.4 / 11.4 |
| rotation + translation | 11.4 / 59.8 | 6.9 / 134.5 |

- **Focal.** Freeing it never helps consistently (factors 0.58-1.16 that trade with the mount
  depth); the 214 vs 203 px pair stays as fitted, held.
- **Rotation + translation** wins LOEO on the own tip but is degenerate (25-57°) and wrecks the far
  arm. **Translation only, focal held** is the candidate: it helps the own tip and does not hurt the
  far arm on the training sets.
- **Fresh set** (s13: 24 never-used episodes, 12 roots, seed 13; blind two-pass read on full-frame
  sheets, check pass, arm identity; 46 targets, 30 checked clicks):

  | role | n | before | translation mount | better |
  |---|---|---|---|---|
  | own tip | 17 | 29.6 (p90 42.6) | **10.6** (p90 19.7) | 17 of 17 |
  | far arm | 13 | 13.2 (p90 21.4) | **17.3** (p90 26.3) | 4 of 13 |

  Fitting on own and far clicks together gives the same fresh result (own 10.7-11.8, far left_color
  13.0 → 17.7).
- **Not written.** The mount fixes the own tip but moves the far arm, the view the wrist cameras are
  mostly used for, from the bar (13.2 px) to 17.3. The own-tip offset is therefore not (only) the
  mount; the own jaws' drawn tip (jaw length/opening as seen at 10-20 cm) is the next suspect.
  Far-arm n is 13 on the fresh set, short of 15. Wrists stay *close*: far arm at the bar (14.5 px on
  n 15 and 13.2 on n 13), own tip ~25-30 px.

**LingYu jaw-tip offset (2026-11-18).** A tool-point offset on the gripper, the wrist mounts and
focals held (`experiments/lingyu_wrist_tool.py`). The clicked tip is the nearer jaw point
`tcp ± (w/2 + a) y + e y + b z + c x` in the recorded `ee` frame: a is the opening at the tip, b the
length, c the offset across the jaw plane, e the asymmetry. Each variant (a subset of a, b, c, e) is
fitted to the own-tip clicks of s11 + s12 (n 21) and chosen by LOEO. It is fitted either per gripper
(own camera) or as one mirrored jaw for both grippers. The far-arm clicks are never fitted. s13 is the
held-out fresh set. Jaw points at the pad centre, as in the mount entry.

| variant | LOEO own | far s11+s12 (n 15) | s13 own (n 17) | s13 far (n 13) |
|---|---|---|---|---|
| none | 24.3 | 14.5 | 29.6 | 13.2 |
| shared jaw, best (abc) | 23.5 | 23.1 | 24.4 | 16.0 |
| per gripper abce (LOEO pick) | **10.2** | 25.9 | 8.4 | 27.4 |
| per gripper ce | 12.3 | 18.8 | 9.6 | 13.8 |
| per gripper c (−1.16 / +1.23 cm) | 15.2 | 19.1 | 14.1 | 12.8 |

- A shared jaw (length, opening, shape) does not move the own tip. Per-gripper offsets fix it (17 of
  17 fresh clicks better), with opposite signs on the two grippers.
- Both wrist cameras sit alike in their own `ee` frames except across the jaw plane (−4.50 vs
  −2.07 cm). The fitted c makes the camera-to-tip distance 3.34 vs 3.31 cm: the clicks ask for
  symmetric cameras relative to the jaws, i.e. a mount correction. That correction costs the far
  arm (entry above), and so does this form: far 14.5 → 19.1 px on the training sets. On the fresh set
  it holds (13.2 → 12.8, n 13). Pooled over all three sets, n 28: 13.6 → 13.5, p90 36.6 → 40.1.
- **Not written**: the far arm does not hold on the training sets, and the LOEO pick wrecks it.
  Wrists stay *close*.

## RoboCOIN lanes 21, 103, 104: video/state lag (2026-11-18)

The lane02 lag check (windowed wrist sync per episode, and checked clicks against the drawing shifted in time)
on lanes 21, 103 and 104. Details: `priors/onboarding/agilex__cobot_magic.md`, "RoboCOIN lanes 21, 103, 104:
video/state lag".
- lane21 (60 episodes, every repo) and lane103 (109, every repo): in sync. lane103's checked clicks are sharpest
  at 0 frames (fresh 13.1 px, 39.9 at -9).
- lane104 (691 episodes, 74 setups): in sync except one repo, `organize_desk_fail` (117 episodes, 2.55 h), at
  -9 frames (-0.3 s) on every episode. Written as `time_offset`; after it the sync reads in sync on 114 of 117.
- No existing click falls in a lagged episode, so the click scores do not move (lane103 13.1, lane104 22.7,
  lane21 54.0 px). lane103's tail (5 of 16 over 30 px) is not a lag.

## lane02 per-setup head camera: the video lags the state (2026-11-18)

robocoin lane02 (114 h): its cam_high sits differently in each of 560 setups without a camera
(`station.cam_high_rgb`). Details, per-setup tables and costs: `priors/onboarding/agilex__cobot_magic.md`,
"lane02 per-setup cam_high". Work: `/e/project1/reformo/blanchon1/archives/r4r-lane02-setups-2026-11-18.tar`.

**Validation set.** 20 never-used setups (≥ 13 episodes, drawn by hours), 6 never-used episodes each.
- Targets were chosen from the state and the dataset camera, never on a first or last frame.
- Three blind readers, then a second blind check of every click and a third look at the hardest 15 with
  the wrist view: 139 checked own-arm clicks in 19 setups.

**Candidates** (median px at 512, n 139; gate: both disjoint samples pass the CLI flags and draw both arms'
jaws within 8 px of each other):

| method | clicks | gated setups with clicks: median, > 30 px |
|---|---|---|
| dataset camera | 47.7 (p90 119.8) | — |
| `r4r mount` (DINO, rotation per setup) | 48.1 | its halves gate: 4 of 8 > 30 px |
| silhouettes (8 frames per episode), mean of two samples | 31.0 | 6 setups, 2 > 30 px |
| silhouettes + right base | 30.7 | 4 setups, 1 > 30 px |
| dataset camera + the setup's lag | 36.6 | — |
| **lag-aware silhouettes**, mean of two samples | **17.0** (p90 76.7) | **10 setups: 17.2 px (n 77), 1 > 30 px** |

- **The video lags the joint state.** Most setups run 0.3 s (9 frames) behind; four are in sync.
  - Two independent measures agree: the click error against the drawing shifted in time (minimum at −8
    frames), and the windowed wrist-camera sync (`r4r.checks.windows`) per episode (216 of 316 informative
    episodes at −0.30 s).
  - It is constant within a setup. Facing frames catch the arms mid-motion, so they show it. The masks
    lagged their state too, which biased the silhouette fits: two samples agreed and both missed by 40 px.
- New per-episode column `time_offset` (frames, added to `kinematics.time_offset`). Written for the 19
  sample setups with a measured lag. The cameras of the 11 gated setups are written too.
- End to end on the sample: 47.7 → 22.8 px (n 139). The written setups are at 17.2: **close**, not passing.
- A common camera correction on top of the per-setup cameras, fitted to the clicks leave-one-setup-out,
  does not gain (17.0 → 18.0).
- An episode's first and last frames are now left out of the silhouette frame candidates and the sync
  windows.

## Method

Per dataset, CPU only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=8`), commit `54b8e49`:

1. `r4r reconstruct <dataset> --plan`: route mix and cost.
2. 10 episodes, seeded (`sha256(name)`), one per data file where possible; restricted to the
   ready stations (abc, openneodata) or the ready episodes (robomind ur5e-real: moving state;
   unitree-z1: episodes 0-2), and to non-full routes for mixed datasets.
   `r4r reconstruct … --episodes … --uncalibrated nan`, then `r4r merge` (twin).
3. Checks from the twin only: columns and feature info against `output-spec.md`, NaN only in
   cameras the side file calls `not calibrated` or the priors ignore, `|q| = 1` and `qw ≥ 0`,
   base pose identity at frame 0 (everywhere for static robots), `meta/episodes` (`r4r/*` columns, `r4r/record`) fields.
4. Overlay from the twin's fields on frames loaded through `LeRobotDataset` (2 episodes ×
   3 frames, every camera): TCP axes, jaw points at ±aperture/2, fingertips, with the twin's
   pose, intrinsics and distortion. Twins without EE columns: the description's meshes (or
   body skeleton when it has no geometry) drawn with the twin's camera and base poses.
5. Ground truth where the dataset records it: per-episode rigid alignment of the record's
   frame, per-camera position/rotation error, EE convention offset (constant) and residual
   (its spread).

Outputs: `/e/scratch/reformo/blanchon1/r4r-cache/verify/out/` (plan, sample, check and GT
JSON per dataset) and `verify/contact-sheet.jpg` (one overlay row per dataset).

## Results (by hours)

Plan: routes after calibration (`fast/light/full`), CPU h / GPU h for the whole dataset.
Sample: routes taken by the 10 episodes. NaN: cameras NaN in the sample, all documented
unless stated.

| dataset | h | plan routes | CPU h / GPU h | sample | NaN | ground truth | overlay |
|---|---|---|---|---|---|---|---|
| syngrasp-1b | 11292 | 4.9M fast | 43 / 0 | 10 fast | none | EE 0.001 mm after the 28.6 mm TCP convention | ok |
| airoa-moma-5k (HSR) | 5025 | fast | 11 / 0 | 10 fast | none | EE vs `end_effector_pose.absolute` (x y z rpy): rotation between frames agrees (0.08° median, 0.9° p95); the record's position frame not resolved (no fixed base or odometry frame fits, 62 mm) | head: robot on the gripper; hand fisheye: fingers at the image edge (status: partial). EE (`hsr`, 3 episodes): TCP between the fingers in head and hand views, jaw points on the finger pads holding a can; aperture 0 when the motor closes past contact (springs), so it reads less than a held object |
| molmobot franka-15.15 | 4406 | fast | 14 / 0 | 10 fast | none | cameras 0.00-0.02 cm, < 0.01°; EE 0.13 mm (5.5 mm TCP convention) | ok |
| axis sim-panda-cohort-01 | 3155 | fast | 5 / 0 | 10 fast | none | (checked before, `output-spec.md`) | ok |
| agibot-world g1-cohort-04 | 2620 | fast (all checked) | 203 / 0 | 10 fast | none | — | ok on heads and top; gripper/aperture (`omnipicker`, 2 episodes): jaw points on the jaw tips open and closed in the hand views |
| abc-130k abc-640x480 (16 stations) | 1752 | light 74k (9 rig setups, 1 neighbour, 6 odd) | 106 / **2.5** | 10 light | none | — | skeleton on both arms in top and wrist views. EE (`yam`, 2 episodes): jaw points on the fingertips open and closed in both wrist views, TCPs on the grippers in top |
| interndata-a1-sim arx-lift-2 | 1516 | fast | 3 / 0 | 10 fast | none | head 0.001 cm; wrists 0.01-0.16 cm (p95 1.4 cm, 2.3°); EE resid 0.7-1.3 mm (p95 8 mm), convention 90° | ok |
| interndata-a1-sim agilex-split-aloha | 1508 | fast | 3 / 0 | 10 fast | none | head 0.002 cm; wrists 0.3-0.6 cm (p95 1.8 cm, 2.5°); EE resid 2.3-4.5 mm (p95 11 mm) | ok |
| groot gr1-arms-and-waist-fourier-hands | 841 | fast | 2 / 0 | 10 fast | none | — | arms on the arms; drawn fingers do not follow the rendered hands. EE (`fourier_hand_*`, 2 episodes): palm frames on the palms; fingertips a few cm off the rendered ones, the thumb tip far off (the hand's joint map, not the preset) |
| interndata-m1 franka-robotiq | 811 | light | 324 / 0 | 10 light | none | EE exact (0.00 mm) vs `eef_position/quaternion` = link8 (−149.3 mm, 45°) | ok |
| abc-130k abc-848x480 (15 stations) | 723 | light (227 full now: top focal unknown) | 31 / 0.2 | 10 light | none | — | skeleton ok. EE (`yam`): same description as abc-640x480 |
| molmoact2-yam bimanual-yam | 704 | light (top camera per episode) | 46 / 0 | 10 light (85 s) | none | — | skeleton on both arms in the top view (fixed 2026-11-16). EE (`yam`) |
| openneodata arx5 (8 stations) | 660 | 31.9k light, 414 neighbour, 1096 odd; 27.6k full now | 52 / **95** | 9 light, 1 fast | none | — | ok |
| interndata-a1-sim franka-5c46641bda | 527 | fast | 1 / 0 | 10 fast | none | head 0.00 cm; hand 0.34 cm (p95 1.1); EE resid 3.5 mm (45.7 mm, 45° convention) | ok |
| agibot-world g2-cohort-01 | 516 | fast | 0.6 / 0 | 10 fast | none | — | ok. EE: the delivered description draws the OmniPicker jaws across the wrist camera's side (camera mount at −8 cm y, jaws on y); corrected description `agibot__g2` (jaws on x) and preset `omnipicker_g2`: jaw points on both jaws in the hand views. The −90° turn and +90° put the plates at the same places (they differ only by which plate is on which side), and no view separates the two plates; the preset is tied to the −90° file. Head cameras: the arms drawn several cm off the real ones in 4 of 17 episodes checked (problem 8) |
| droid | 512 | 95.6k fast (checked), **8 full** | 66 / 0.02 | 3 fast, 7 light (flagged) | none | — | ok |
| robointer-droid | 512 | as droid, 8 full | 66 / 0.02 | 7 fast, 3 light | none | — | ok |
| galaxea-open-world r1-lite | 484 | fast | 0.3 / 0 | 10 fast | none | — | fingers on the wrist fingers; base motion not checkable on video (fixed 2026-11-16). EE (`galaxea_r1_lite`) |
| molmobot rby1-door-opening | 426 | fast | 0.7 / 0 | 10 fast | none | cameras 0.02-0.03 cm, 0.01° | ok |
| openneodata flexiv-rizon4 (1 station) | 412 | fast 444 / full 20.4k now | 0.4 / 0 | 10 fast | left_wrist (ignored) | — | ok |
| realsource-world | 341 | fast | 0.4 / 0 | 10 fast | none | — | meshes on the wrist grippers. EE (`rs02_tool`, 2 episodes): jaw points on the pad tips open and closed in the hand views |
| groot panda-omron-base | 273 | light | 100 / 0 | 10 light | none | — | ok |
| hiw-500 (added 2026-11-16) | 378 | fast | 0.4 / 0 | 10 fast | none (base pose NaN by design, `robot.base_pose: false`) | — | head points on the arms (episodes 604, 11969, from the twin's fields); wrists checked on the feet separately. Known exception: the head is 20-50 px off in clothes washing (14.7 h) and one bedroom home. No EE columns (Dex1 not modelled) |
| robocoin lane00-realman (added 2026-11-16, partial) | 154 | fast, all 3 cameras not calibrated | 0.2 / 0.25 | 10 fast | all 3 cameras (not calibrated) | — | head and wrists NaN; the former held head pose missed the grippers (`hiw-lane00/o/twin_l00.png`) and was removed |
| groot r1-pro (3 of 18 roots) | 254 / 20 / 10 | fast | ~0 | 10 fast each | none | — | arm meshes on the arms. EE (`galaxea_r1_pro`, root 88b8…, 2 episodes): jaw points on the other arm's fingertips seen from each wrist; own fingertips at the wrist image edges |
| agibot-world g2-cohort-02 / -03 | 198 / 6 | fast | ~0 | 10 fast | none | — | ok; EE as g2-cohort-01 (corrected description) |
| molmobot rby1-open / pick-10 / pick-15.15 | 189 / 143 / 55 | fast | ~0 | 10 fast | none | cameras ≤ 0.04 cm, ≤ 0.015°; EE 0.1-0.2 mm (30.3 mm, 180° convention) | ok |
| interndata-a1-sim genie-1 | 174 | fast | 0.5 / 0 | 10 fast | none | head 0.25 cm; wrists 0.2-1.1 cm (p95 3-4 cm, 4°); EE resid 1 mm, **p95 29 mm**; EE vs `states.*_tcp_to_robot_pose`: record TCP 76 mm further along z than ours (0.219 m from the gripper base, beyond the description's jaw tips), axes turned 90° about z, residual 1.1-1.6 mm median (p95 24-29 mm); aperture = 0.127 · `states.*_gripper.position` (1 = open) | ok; jaw points on the jaws |
| openneodata aloha | 157 | light (third view per episode) | 17 / 0 | 10 light | none | — | arms on the real ones within a few cm in the third view, right gripper up to ~5 cm off in one episode; wrist fingers approximate (fixed 2026-11-16) |
| interndata-a1-sim franka-b090d20bcf | 142 | fast | 0.5 / 0 | 10 fast | none | head 0.00 cm; hand 0.43 cm / 0.74°; EE resid 4.1 mm | ok |
| axis sim-sawyer-cohort-02 | 108 | fast | 0.1 / 0 | 10 fast | none | — | meshes on the arm. **No EE columns**: the description has no gripper, and the recorded finger values (state 7: 0 / 0.040, state 8: −0.030 / 0, two-valued) do not fit robosuite's Rethink gripper (finger ranges −0.0115..0.0208 / −0.0208..0.0115 m), so the simulated gripper is not the published one and its pads and closing axis cannot be placed |
| interndata-m1 franka-panda | 64 | light | 25 / 0 | 10 light | none | EE position exact (0.00 mm) at link8 | ok |
| open-x-embodiment maniskill-sim | 63 | fast (main camera per episode: 6 setups) | 0.3 / 0 | 10 fast | none | EE exact; cameras 0.00 cm in all 10 (fixed 2026-11-16) | ok |
| robomind agilex-real | 59 | fast | 0.1 / 0 | 10 fast | none | — | right gripper on the real one in camera_front, jaw points on the wrist jaws (fixed 2026-11-16) |
| deco50 body35 | 45 | fast | 0.1 / 0 | 10 fast | none | — | hands approximate (frames off by ~5% of the width in one episode) |
| rw-rl r1lite-spray-bottle-head-install | 44 | fast | ~0 | 10 fast | none | — | meshes on the jaws and arms. EE (`galaxea_r1_lite`, 2 episodes): jaw points on the fingertips open and closed in both wrist views; vs `left/right_ee_pose`: relative rotations agree (0.02° / 0.08° median), positions not in a fixed base frame (residual 22-49 mm, the record's frame moves with the torso) |
| robomind ur5e-real (moving episodes) | 36 | fast in 125 sessions; 35 sessions (4,392 episodes) not calibrated | 0.2 / 0 | 10 fast | camera_top in 2 (uncalibrated sessions) | — | arm on the real one in the 8 held episodes; one moving episode per session read (fixed 2026-11-16) |
| rw-rl r1lite-shelf-restock / tissue-box / scan-item / plug-charger | 33 / 33 / 30 / 25 | fast | ~0 / 0 | 10 fast each | none | — | fingers on the wrist fingers; base motion not checkable on video (fixed 2026-11-16). EE (`galaxea_r1_lite`) as spray-bottle |
| rw-rl g2-box-unpack-pack (+ carton, auto-parts, zip-tie, key) | 32 (+64) | fast | ~0 | 10 fast each | stereo pair (ignored) | — | ok; EE (`omnipicker_g2`, box-unpack 2 episodes): as g2-cohort-01 |
| rdt-ft-data | 30 | fast | 0.1 / 0 | 10 fast | none | — | cam_high sees the grippers only at its top edge, TCPs drawn near them; right base weakly pinned (fixed 2026-11-16) |
| xvla-soft-fold | 26 | fast | ~0 / 0 | 10 fast | none | — | TCPs on both grippers in cam_high; one episode-end frame off (its streams out of step) (fixed 2026-11-16) |
| abc-130k abc-1280x720 | 23 | light | 1.4 / 0 | 10 light | none | — | skeleton ok. EE (`yam`) |
| humanoid-everyday h1 | 15 | fast | ~0 | 10 fast | none | — | ok (hands, fingertips) |
| groot panda-dex-rh / panda | 14 / 12 | fast | ~0 | 10 fast | none | — | ego/front ok; dex-rh EE is typed parallel (dex hands not in the description) |
| community-v3 unitree-z1 (eps 0-2) | 9 | light | 1.7 / 0 | 3 light | none | — | arm mesh on the arm. EE (`z1`, 2 episodes): TCP on the jaws in top; jaw opening 0.04-0.08 m |
| molmobot franka-pick-and-place-fps5 | 9 | fast | ~0 | 10 fast | none | cameras 0.00 cm; EE 0.05 mm | ok |
| dexmimicgen transport | 6 | fast | ~0 | 10 fast | none | — | ok |

Every merged twin passed the format checks: columns and shapes as specified, `|q| − 1 <
1e-4` and `qw ≥ 0` everywhere, base identity at frame 0 (and in every frame for static
robots), `meta/episodes` (`r4r/*` columns, `r4r/record`) with every dataset and per-episode field, NaN only where the side file
says `not calibrated` or the camera is ignored (`camera.calibrated: false`).

## Problems found

1. **Ready in the onboarding table, but the calibration is not in the priors.** Every
   sampled episode fails with `--uncalibrated nan` (and would take the full GPU solve without
   it); `--plan` counts them as "rig setups 1":
   - right arm base placement not written: molmoact2-yam bimanual-yam (704 h; the 2026-11-15
     rig result, right base (−0.029, +0.197, +0.002) m / 6.8°, is only in the notes),
     openneodata aloha, robomind agilex-real, rdt-ft-data;
   - no `base_odometry.correction`: galaxea-open-world r1-lite (484 h) and rw-rl
     r1lite-shelf-restock, -tissue-box, -scan-item, -plug-charger;
   - focal unknown for every camera: xvla-soft-fold.

   **Fixed 2026-11-16:** every one of these rigs had a `--save` file; the values were written
   from it as `rig --write` would (body corrections `E = nominal⁻¹ · fitted`, ranges = group
   disagreement; odometry gains with `odometry.fit_gain` against the saved base; xvla's focals
   and cam_high pose). openneodata aloha's third view is now episode scope (it is re-placed
   between sessions). Each was re-run as above (rows marked "fixed 2026-11-16"). Weak spots:
   agilex-real and rdt right bases (groups 6-8 cm / 10-14° apart), the r1lite gains (two fits
   differ by ~20 %; tissue-box, scan-item and plug-charger reuse shelf-restock's).
2. **No end-effector columns** (no `ee` block and no preset matches): fixed 2026-11-16 by
   presets keyed on the descriptions (`hsr`, `yam`, `z1`, `rs02_tool`, `galaxea_r1_pro`,
   `galaxea_r1_lite`, `fourier_hand_*`) for airoa-moma-5k, abc-130k, molmoact2-yam, gr1,
   groot r1-pro, realsource-world, r1lite (rw-rl and galaxea-open-world) and unitree-z1 (single
   and dual). Still none: axis sim-sawyer (the description has no gripper). HSR reads 0 when
   its motor closes past contact; GR1's fingertips follow the description's finger map, which
   does not match the rendered hands.
3. **maniskill-sim cameras are not one setup.** The delivered `main_camera_extrinsic_cv`
   takes 5 distinct values over the 30,213 episodes (22,046 / 4,597 / 1,691 / 971 / 908);
   the priors hold the most common one for all, so ~27% of episodes get a wrong static
   camera (24 cm / 90° off in sampled episode 2065). EE and wrist are exact.
   **Fixed 2026-11-16:** in the base frame there are 6 setups (the robot base also moves:
   17,151 / 4,895 / 4,597 / 1,691 / 971 / 908); every episode's main camera is now in
   `maniskill-sim.episodes.parquet`. Ground truth: 0.00 cm on all 10 sampled episodes.
4. **robomind ur5e-real** (ready for the moving episodes): its only camera, `camera_top`,
   is `not calibrated` in all sampled episodes (plan: 1 placement pending), so the twin
   has no calibrated camera.
   **Partly fixed 2026-11-16:** the camera is re-placed between recording sessions and is the
   only camera, so no automatic per-episode or per-setup route exists for it (light needs a
   second camera, `r4r station` checks against wrist links). Stations = source archives (167);
   the rig pose is held for the 125 sessions whose sampled episode draws the arm on the real one
   (1,473 of 2,733 moving episodes); 35 sessions stay NaN (30 visibly 5-10 cm off or another
   room, 5 not judgeable). They need one rig each or transferred picks.
5. **omnipicker grippers** (AgiBot G1/G2, genie-1, rw-rl g2): fixed 2026-11-16, pads on the
   jaw plates (`gripper` and `aperture`, 0 to 0.129 m). The G2 description draws its jaws
   across the wrist camera's side; G2 priors now use the corrected `agibot__g2` description
   (jaws on the base's x) and the `omnipicker_g2` preset. g2a-simulation: its gripper columns
   (state 0-1) are now mapped as on the real G2; the rendered jaws spread across the hand
   view and the drawn ones land on them.
6. **Light route on a loaded login node:** with default threading (~300 threads per process)
   10 light episodes took over 16 minutes; with `OMP_NUM_THREADS=8`, 150-170 s.
   **Fixed 2026-11-16:** `r4r reconstruct` sets 8 threads (torch, OpenCV, exported to the
   environment) unless `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS` is set; 3 light
   yam episodes with no thread setting: 21 s.
7. Ground-truth outliers worth a look: genie-1 EE residual p95 29 mm and wrist cameras p95
   3-4 cm (median ~1 mm / 0.2-1 cm, so frames during fast motion); a1-sim wrists p95
   1-2 cm generally.
8. **G2 head cameras vs the arms** (checked on held calibration, 2026-11-16): the arms are drawn
   several cm off the real ones in the head views in 4 of 17 episodes checked: 1696, 10102,
   1600, 2000 (g2-cohort-01, supermarket aisles with a shopping cart; 22426 slightly). They
   sit on the real arms in 7906, 8166, 12243, 17602, 17708, 22336, 22777, g2-cohort-02 1217,
   4251, 7714, g2-cohort-03 113 and rw-rl g2-box 56. In 1696 the offset changes over time
   (up and to the left early on, gone at frame 2255 after a light solve). Ruled out:
   - waist mapping: head and arms both hang on `body_link5`, so the waist does not move one
     against the other;
   - recorded poses: the arm end poses equal FK on `arm_base_link` (0.0 mm), and the recorded
     head camera is 1.4-2.3 cm / 0.5-2.3° from FK in every episode, 1696 included;
   - head joints: flipping the pan sign makes 22777 worse, flipping the roll sign does not fix 1696, and a tilt
     offset fixes one moment but not the others;
   - state lag: ±20 and ±60 frames make no difference.
   Not fixed: no single priors or description value fits these episodes. The likely cause is
   something the record does not capture in these sessions, such as the arms deflecting while
   pushing the cart. A per-episode solve of the head cameras (light route, scope `episode`)
   moves top_head by 7 cm / 3° in 1696 but cannot follow a change within the episode.
   The sync check (`r4r check`, [above](#automatic-per-episode-checks-2026-11-16)) puts
   10102 and 26517 at mean ρ −0.21 and −0.08. Their image motion does not follow their state,
   which points at the record (or its timing) rather than the camera.

**HSR click re-check and silhouette head mount (2026-11-18).** The 49 existing head clicks
re-checked (nearest-fingertip metric, so no midpoint error): 14.3 px on 41 kept. A new fresh
set (52 random episodes, blind reader + check, 15 tips): 8.2 px; both fresh sets 10.6 px (n 28,
90 % 8.3-12.7): airoa-moma-5k passes with its current priors. A per-unit silhouette refinement of
the head mount (SAM 3 masks, in the head frame) only finds a shared mesh-vs-mask bias (raw 15.2 px
fresh, bias removed 10.6): not written. Details in `priors/onboarding/toyota__hsr.md`.

**HSR uncovered units (2026-11-18).** hsrc33 and hsrd28 take their `r4r mount` stations (halves
0.34° / 0.53°; fresh checked clicks 11.4 → 9.1 px and 23.9 → 21.9 px, n 9 each); hsrd019 fails
the gate and stays at the dataset mount (95 h, not validated). airoa-moma-5k passing on 49 of 50
units: 9.7 px on 35 fresh checked clicks. Covered part 48 of 50 units (4,927 h): hsrd28 left out (its own fresh clicks 21.9 px).

**G2 cohort-02 sync and hand views (2026-11-18).** `r4r check --sync-windows` flags 14 of 42 random
episodes (33 %); no constant offset clears them (one cleared), including 2077 (the 89.5 px click).
The wrist-camera mount is confirmed by the own jaws in the hand views. On in-sync episodes the
other-arm hand views give 10.9 px (n 5, checked), not ~44 px: the earlier hand-view failure was
the out-of-sync episodes. Nothing written; status close. Details in `priors/onboarding/agibot__g2.md`.

**robocoin lane02 genfit (2026-11-18).** 17 checked own-arm clicks on open-gripper frames of 15
setups without their own camera (200 targets read): LOEO none 35.1 px, best (left base) 29.1, a
17 % gain. lane02's cam_high is per setup (466 setups), so a dataset-level camera or base
correction cannot fix it. Not written; details in `priors/onboarding/agilex__cobot_magic.md`.

## Per-file top camera: Kai0 method and gates, ark-426f static view (2026-11-18)

Both from the unseen overlays: grippers right, top camera NaN where never fitted. Fresh files
only, checked own-arm clicks (pass 1, pass 2, check, identity), no first or last frame (the
silhouette frame candidates and click moments now skip them). Archive
`/e/project1/reformo/blanchon1/archives/kai0-r7-2026-11-18.tar.gz`. Pixels at 640 (Kai0).

- **Kai0, 24 fresh files (6 per base root), 100 identified clicks.** The pooled per-file
  silhouette fit (5 episodes) beats seeding from the nearest calibrated file and the root mean:
  task_a--base 13.6 px (n 24) vs 49.0 / 46.5; task_a--dagger 17.9 (n 22) vs 20.3 / 19.9. 2-episode
  fits: same median, longer tail. task_b--base: right arm 12.1 px, left 36.7 (arm model);
  task_c--base 60.8 px with every camera (X5 arm model).
- **Gates do not predict click error on Kai0.** Piper files: the CLI gate passes 7 of 18 and
  flags 9 good files (flag precision 0.10); clicks on flagged files 17.7 px vs 16.1 on passing.
  Relaxed thresholds or A/B drawn-tip agreement catch no bad file. Errors that remain are per
  root and per arm (arm model), visible to per-root clicks, not to a per-file camera gate.
- **Written:** every sampled task_a per-file fit (12 files) and task_a--base's stations copied to
  task_a--advantage. Full task_a run projected at ~12 CPU-h, ~20 GPU-min, ~16 GB (not run).
- **robomind2 ark-426f static view** (NaN: no pose in the priors). Per-segment silhouettes on 10
  fresh segments: 1 of 10 pass, own-arm 67.1 px (n 14, 71 % > 30); the camera moves within
  segments and sees the arms only when reaching. Not written. Details in
  `priors/onboarding/kai0.md` (round 7) and `priors/onboarding/arx__x5.md`.

## Kai0 arm models from clicks: task_b--base left arm, task_c--base X5 arms (2026-11-18)

One-time calibration on round 7's checked own-arm clicks (task_b 31, task_c 23) with the per-file
cameras held; model chosen by leave-one-episode-out (task_b: left j1-j3 offsets, LOEO 18.4 → 12.0
px; task_c: both bases, j2 / j3 / j5, TCP, 60.8 → 21.2); validated on 8 fresh files per root (48
checked, identified clicks, cameras refitted under each model). Fresh medians, current → model:
task_b 25.9 → 24.7 px (left 28.9 → 30.0), task_c 21.7 → 37.3 (left 66.9 → 44.5, right 11.2 →
36.0). Below the 30 % bar on both: **not written.** A model chosen on calibration + fresh clicks
together does no better on the second fresh draw (task_b 14.9 → 19.1, task_c 10.4 → 31.0). The
error moves with the file and the moment, not with the arm. Details in `priors/onboarding/kai0.md`
(round 8); archive `/e/project1/reformo/blanchon1/archives/kai0-r8-2026-11-18.tar.gz`.

## Galbot G1 (robocoin lane102, 105, 22, 04, 108, 24): onboarding from checked clicks (2026-11-18)

Six RoboCOIN roots of one robot in two variants (196 h). Details, fits and tips: `priors/onboarding/galbot__g1.md`,
"2026-11-18 refit and validation". Records: `/e/project1/reformo/blanchon1/archives/galbot-g1-2026-11-18.tar`.

- **What changed:** an `ee` block for the Galbot linkage gripper (no preset matched, so no end effector was written
  before); one mount correction per camera group fitted on checked calibration clicks (head pair on lane102 with
  ARROW's focal 237.9 px; wrists from own-finger pad clicks, both pads, both sides pooled); base pose written NaN
  (`base_pose: false`) because the recorded odometry is not validated and every camera rides on the robot.
- **Fresh checked clicks** (never-used episodes from `clicks sample`, `r4r.viz.reader` pass1/pass2, check pass, arm
  identity on scene clicks: 11 of 11 on the target's arm):

  | variant | set | n | median | p90 | > 30 px | verdict |
  |---|---|---|---|---|---|---|
  | A (lane102/105/22, 129 h) | pooled | 30 | **15.2** | 35.6 | 13 % | **passing** |
  | A | head stereo | 10 | 18.3 | 36.1 | 20 % | passing, tail |
  | A | own-finger wrists | 19 | 11.4 | 27.0 | 5 % | passing |
  | B (lane04/108/24, 66 h) | own-finger wrists | 30 | **5.0** | 9.7 | 0 % | **passing** |
  | B | head (cam_high_rgb, cam_front_head_rgb) | 7 | 22.9 | 39.2 | 29 % | **fails**: written NaN |

  Before the refit (by-eye mounts), the calibration clicks stood at 56 px (variant A head), 21.6 px (A wrists) and
  70.5 px (B wrists). Leave-one-episode-out on the calibration clicks: A head 11.7, A wrists 7.8, B wrists 5.1 px.
- **Limits:** own-finger clicks validate the wrist mount against its own gripper; the one cross-arm wrist click
  (lane102 left wrist seeing the right arm) is 199.5 px off. The variant B head errors change sign between episodes
  (no dataset-level mount lowers them; the drawn jaws are open where the real ones look closed).
- **Production sample** (`r4r produce`, 41 never-used episodes, the configured route): every episode fast, none
  failed; 7.7-8.3 CPU-s and 4.5-5.6 GPU-s per episode on A, 4.1-5.1 CPU-s and 7-12 GPU-s on B (GPU is the mask QA
  with SAM 3 loaded per small shard).

## HF calibration passes: fresh checked clicks (2026-11-18, evening)

The HF Jobs silhouette passes of branch `calib-passes` (masks on l4x1, fits on cpu-upgrade; written
where the gate passed) checked on never-used episodes before merging. Per dataset: random written
stations that main did not have, 2 episodes each, outside every fit, held, second-sample and lag
sample (and Kai0 rounds 7-8, lane02's earlier used list); plus 2-3 gate-flagged stations scored
with their stored rejected pose. Targets per arm: Kai0 widest-open moments (round 7), lane02 and
molmoact2 facing moments; never a first or last frame. A fresh blind reader agent per dataset
(`r4r.viz.reader` pass 1, pass 2, check, identity; nothing drawn, targets stripped of drawn points
and group). Own-arm error at 512 px. Before = main's priors on the same clicks. Tools, plans and
per-click scores: `experiments/calibval/`; archive `/e/project1/reformo/blanchon1/archives/calibval-2026-11-18.tar`.

| dataset | written by the pass | stations clicked | before (main) | after (calib-passes) | verdict |
|---|---|---|---|---|---|
| Kai0 task_a--base (+ advantage, same videos) | 309 of 365 files, 25.4 h | 12 files, 20 episodes | top_head NaN | **18.2 px** (n 37, p90 62.3, 27 % > 30) | passes, long tail |
| Kai0 task_a--dagger | 358 of 415 files, 18.4 h | 11 files, 21 episodes | top_head NaN | **15.7 px** (n 42, p90 29.3, 10 % > 30) | passes |
| molmoact2 bimanual-yam (top) | 395 of 412 runs, 586 h | 14 runs, 26 episodes | 14.9 px light route (p90 43.1, 17 % > 30) | **5.4 px** (n 65, p90 12.1, 2 % > 30; 55 better, 6 worse) | passes |
| robocoin lane02 (cam_high) | 79 of 255 setups (+ time_offset in 211), 38.6 h | 12 setups, 23 episodes | 34.3 px dataset camera (p90 71.6, 58 % > 30) | **14.5 px** (n 55, p90 32.6, 13 % > 30; 42 better, 11 worse) | written part passes; dataset close |

Readers: 120 / 116 / 168 / 112 targets, 40 / 55 / 73 / 66 checked identified clicks (Kai0 base,
dagger, molmoact2 in two draws, lane02); most nulls are jaws in cloth, held objects or blur. The
Kai0 base tail is per episode, not arm identity: on every tail click the other arm is 130-520 px
away. Kai0 at 640 native: 22.8 / 19.6 px.

**Gate reliability** (rejected poses of flagged stations against the written ones):

| dataset | written: stations with median > 30 px | flagged, rejected pose: n / median | flagged stations > 30 px |
|---|---|---|---|
| Kai0 task_a--base | 2 of 12 (each n 1) | 3 / 37.2 (2 files) | 1 of 2 |
| Kai0 task_a--dagger | 1 of 11 (30.3, n 2) | 13 / 24.7 (3 files) | 0 of 3 (2 at 27-28) |
| lane02 | 3 of 12 (30.6-35.9) | 11 / 23.7 (3 setups) | 1 of 3 (127.5, n 1) |
| molmoact2 | 0 of 14 | 8 / 8.4 (2 runs) | 0 of 2 |

- On Kai0 and lane02 the gate separates on average (flagged poses 6-19 px worse) but lets through
  about 1 in 6 setups over 30 px and rejects some fits that are fine (Kai0 c0-f014 14.3 px).
- On molmoact2 the gate is conservative: both flagged runs would pass the bar (8.4 px), so writing
  the rejected poses of its 17 flagged runs (32.8 h) is probably safe; not done here.
- Flagged samples are thin (8-13 clicks per dataset): an estimate, not a measured rate.

**Merged into main:** all four parts (the priors of `calib-passes`). Status: Kai0 task_a--base,
task_a--advantage, task_a--dagger and molmoact2 passing; lane02 close (failing before): 61.9 h on
per-setup cameras, 52.0 h still on the dataset camera (gate-flagged 39.7 h, never tried 12.3 h),
which is not representative of the clicked part. Inventory rows of these five roots refreshed:
`archives/status-2026-11-18/inventory-calibval-2026-11-18.csv`.

**molmoact2 gate-flagged runs written (2026-11-18, later).** The 17 runs the gate flagged (32.8 h)
were scored with their stored rejected poses on 24 never-used episodes of 12 of them (seed 1191;
excluded: fits, held, the earlier flagged episodes), facing targets, a fresh blind reader (pass 1,
pass 2, check, identity): 27 checked own-arm clicks on 9 runs, **9.3 px** (p90 21.0, 4 % > 30)
against 14.0 px on the per-episode light route (p90 22.4). Under the bar, so the rejected poses are
written for all 17 runs (held 2 cm / 2 deg, `fitted.accepted` says why); those episodes now route
fast. With the earlier 8 clicks: 35 clicks, every flagged run that was clicked under 20 px except
auto-31449 (11.1, one click at 51.5). Archive: `archives/calibval-late-2026-11-18.tar`.

## robocoin lane02 gate-flagged setups: rejected poses (2026-11-19)

The 176 lane02 setups the HF silhouette gate flagged (39.7 h) kept the dataset camera. Their stored
rejected poses on 42 fresh checked own-arm facing clicks (17 setups, 31 never-used episodes, 8 setups
per gate reason drawn by hours): **16.6 px** (p90 87.4, 19 % > 30) against 66.5 px on the dataset
camera. Written for all 176 (as molmoact2's); the 294 setups under 13 episodes and the 27 with no
fit (26 h) are now cam_high NaN instead of the dataset camera. With the gate-passing set (14.5 px,
n 55): pooled 15.6 px (n 97): lane02 passing. Details: `priors/onboarding/agilex__cobot_magic.md`,
'lane02 gate-flagged setups'.

## hiw-500, robocoin lane02 / lane103 / lane104: fresh blind-checked clicks (2026-11-19)

Fresh random never-used episodes (every earlier click, fit, training and calibration episode
excluded), facing targets of the head view (both arms, never the first or last frame), a fresh
blind reader agent per set (`r4r.viz.reader` pass 1 → pass 2 → apply → check → identity; nothing
drawn), scored on the arm the identity pass saw. px at 512 (hiw-500: at 256 in brackets).

| dataset | h | change | n (episodes) | before | after | p90 | > 30 px | status |
|---|---|---|---|---|---|---|---|---|
| hiw-500 | 378 | Dex1 in the description, TCP at the jaw tips, per-episode arm offsets (`arm_offsets` stage) | 45 (22) | 20.5 (10.3) | **8.3 (4.1)** | 27.6 | 29 → 7 % | passing (was failing) |
| robocoin lane103 | 62 | none here: the 2026-11-18 arm bases, now on a fresh set | 93 (30) | 31.6 | **13.3** | 42.7 | 56 → 19 % | passing (was failing) |
| robocoin lane104 | 55 | none here: the 2026-11-17 per-setup cam_head_rgb, now on a fresh set | 42 (23) | 27.3 | **18.5** | 33.7 | 43 → 17 % | passing (was close) |
| robocoin lane02, gate-flagged setups | 39.7 of 114 | independent re-read of the fork's 84 targets | 44 (32) | 54.8 | **17.3** | 119.7 | 77 → 25 % | passing (pooled 16.4 px, n 99) |

- hiw-500 is scored on the jaw line (TCP ± 5 cm; no gripper state is recorded); 8.9 px with an
  8 cm line, 24.6 on the TCP point alone (each click is on one jaw). Development: the 2026-11-17
  flange set 12.4 → 7.3 px at 256 (n 22). Records: `priors/onboarding/unitree__g1.md`, 'hiw-500
  Dex1 and per-episode arm offsets'; `priors/onboarding/agilex__cobot_magic.md`, 'lane103 and
  lane104 fresh validation', 'Independent blind re-read'. Archive:
  `/e/project1/reformo/blanchon1/archives/rc-hiw-2026-11-19.tar`.

## hiw-500 wrist cameras: fresh checked clicks (2026-11-20)

The head passes (8.3 px, n 45); the wrists were published unvalidated. 170 fresh episodes through
`r4r produce` (arm offsets applied), blind reads (`r4r.viz.reader` pass 1/2, check), jaw-line
metric, px at 512, fit and held-out halves fixed before scoring:

| camera | other arm: n, median (held-out) | own jaws: n, median | best per-dataset fix (held-out, other arm) | verdict |
|---|---|---|---|---|
| left_wrist | 39, 30.7 (40.2, n 19) | 9, 79.3 | 6-DoF mount 38.2 (unstable across halves) | NaN |
| right_wrist | 25, 53.4 (51.3, n 9) | 12, 37.8 | 6-DoF mount 43.2 | NaN |

Both wrists are written NaN (`nan_cameras`); record: `priors/onboarding/unitree__g1.md`, 'hiw-500
wrist cameras'.

## AgiBot G1 cohort-04 pre-release validation (2026-11-20)

Fresh never-used episodes (100 for clicks, 20 of them driving), separate blind reader agents
(`r4r.viz.reader` pass 1, pass 2, check, identity; nothing drawn), px at 512, scored on the arm
seen; the route chosen on batch 1 (60 episodes), batch 2 (40 episodes) held out. Adopted route:
`r4r correct` top_head with a pinned classifier (the validated 2026-11-16 one), gate 15 deg (was 6),
head fisheyes carried with corrections >= 7 deg; back fisheyes NaN; driving episodes base NaN.

| camera | n | median | held out (batch 2) | without `r4r correct` |
|---|---|---|---|---|
| top_head | 57 | 15.0 (p90 29.3) | 15.1 (n 23, p90 20.0) | 22.8 |
| head_center_fisheye | 64 | 9.0 | 8.9 (n 37) | 9.0 |
| head_left_fisheye | 50 | 10.1 | 11.1 (n 33) | 10.1 |
| head_right_fisheye | 57 | 8.9 | 8.9 (n 33) | 8.9 |

- The HF pilot's classifier (trained on its first shard, 34 contiguous episodes holding a 12 deg
  block; reproduced to 0.035 deg) gives top_head 20.4 px on batch 1 (n 34) where the pinned one
  gives 14.9; a classifier newly trained on 35 spread episodes 15.6 (batch 1), 14.0 (held out).
- Gate: corrections of 6-10 deg on batch 1 take top_head 36-60 -> 2-15 px (n 3); pilot episodes
  85247-85279 need 12-12.7 deg (three classifiers agree) and are drawn ~90 px off in every head
  view without it (overlays `archives/g1-prerelease-2026-11-20/`).
- Driving episodes at moving frames: top_head 16.0 px (n 11, 4 > 30 px), fisheyes 8.6 (n 23).
- Records: `priors/onboarding/agibot__g1.md`, 'Pre-release validation'; scripts `experiments/g1hiw/`.
