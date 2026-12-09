# Egocentric datasets: what we have, what is missing, how to fix (2026-12-01)

Source: read-only inventory of the 83 roots tagged egocentric in the viewer catalog (reports and
overlays under `/tmp/blanchon1/ego/`). Target format: [`ego-spec.md`](ego-spec.md).
✅ present and checked on overlays · ⚠️ present, needs a fix or check · ❌ missing.

## Ready or nearly ready (≈ 89k h)

| Dataset | Hours | Intrinsics | Head / camera pose | Hands | To do |
|---|---:|---|---|---|---|
| human-1m 22310db8 stereo (3 roots) | 41,936 | ✅ double sphere per episode | ✅ cam→world, z-up | ✅ 21 MediaPipe, camera frame | KB4 fit of the lens; right eye from `T_left_right` (inverted) |
| human-1m ee4c2f1e stereo-720p | 22,002 | ✅ rectified pinhole (4:3 squeezed) | ✅ | ✅ (some all-zero rows marked valid) | explain 10–20 px offset (lag?); validity rule |
| robocap-10k | 10,008 | ✅ undistorted pinhole | ✅ SLAM, FLU | ✅ 21 + MANO | per-view extrinsics on only 4 % of episodes: reuse the same device's calibration |
| egosuite EgoStand / body (7 roots) | 8,664 | ✅ per frame, rectified stereo | ✅ per frame | ✅ 21 + body 22 | flag `has_hands` in the catalog |
| egosuite EgoPro A–D (15 roots) | 938 | ✅ head; wrist K only | ✅ head; ❌ wrist cams | ✅ | wrist extrinsics: hand-eye fit from hands seen in both views |
| openaoe-2000h | 962 | ✅ per episode | ✅ metric SLAM | ✅ MANO params (joints by forward pass) | needs `MANO_LEFT`; root says 26 fps, card 30 |
| holoassist | 58 | ✅ | ✅ | ✅ 26 HoloLens + existing 21 | 10–30 px offset in some episodes: lag fit |
| stera-10m | 181 | ⚠️ upstream per session | ✅ ARKit (OpenGL axes) + tracking state | ✅ 21 + MANO (invalid = zeros) | pull upstream K by `session_id` |
| hrdexdb (human) | 2 | ✅ ego_left; ❌ ego_right | static rig | ✅ right hand, MANO | fetch the full rig calibration |
| realomni-10kh | 8,846 | ✅ (already r4r) | ✅ | n/a (UMI grippers) | none |

## Missing pieces, with proposed fixes (≈ 74k h)

| Dataset | Hours | Missing | Proposed fix |
|---|---:|---|---|
| human-1m mono / dc2746cb / d0d4ed55 (5 roots) | 34,272 | ❌ intrinsics (not even upstream) | **Fit K from the hands**: 3D joints in the camera frame + a 2D hand detector give `u = fx·x/z + cx` (linear least squares), per vendor/device; check on overlays |
| hubego-100k | 20,106 | ❌ pose, ❌ hands; K only from per-device diagonal FOV | K from FOV (check with a learned calibrator); pose: monocular SLAM (orientation from upstream phone attitude can anchor gravity); hands: ViDiHand2 |
| rekadaily-10k | 7,830 | ❌ everything (device metadata stripped); letterboxed 512×384 | learned single-image calibration (e.g. GeoCalib / MoGe focal, per clip, median), SLAM for pose, ViDiHand2; shift cy for the 48 px bars |
| gen-humanwholebody | 2,490 | ❌ in root; ✅ upstream MCAP (double sphere, head, hands, body) | **extraction job**: stream the upstream MCAPs (~7 TB) on HF CPU jobs, keep only calibration / head / hands / body topics |
| gen-humanego (2 roots) | 1,848 | ❌ K in root, ⚠️ head pose on 1.2 % of rows; ✅ upstream MCAP | same extraction job (`camera_info`, `/robot0/vio/eef_pose`); fix the 120° `T_b_c` body-frame mismatch |
| tracker-pov (5 roots) | 1,197 | ❌ everything | **to be removed** (user, 2026-12-01; held until removals are approved) |
| egoverse aria / mecka | 1,147 | ❌ pose; ⚠️ aria "scale" setup has visible barrel distortion but distortion 0; hands = wrist + 5 tips only | SLAM for pose; self-calibrate the aria scale distortion; hands with `joint_valid` false on the missing joints (ViDiHand2 later fills them) |
| xperience-10m | 1,057 | ⚠️ pose needs a per-device transform the root can't map; some frames 50–80 px off | NaN pose until the device mapping is recovered (match episodes to upstream by content); find the cause of the off frames |
| dreamzero-egoverse-360 | 834 | ❌ K, pose, hands | same clips as egoverse mecka (task + length): inherit mecka K and hands |
| stereo-550 | 549 | ⚠️ K upstream (pinhole + radtan); ❌ pose, ❌ hands | pull upstream `calibration.json`; stereo VO for metric pose; ViDiHand2 |
| captaincook4d (3 roots) | 267 | HoloLens root: ⚠️ upstream `pv_pose` + `spatial` (pickles); GoPro roots ❌ | extract HoloLens pose + hands upstream; GoPro: learned calibration (GoPro lens profiles are published) + ViDiHand2 |
| axis (2 human roots) | 106 | ⚠️ placeholder K (f = 900 at 1080p); upstream SLAM pose + `tracking_ok` dropped | restore pose from upstream; self-calibrate K (hands are in world: project with pose, fit K) |
| touchscale | 100 | ⚠️ distortion upstream only; ❌ pose; ❌ hands (tactile gloves) | pull distortion; SLAM for pose; ViDiHand2 |
| humangen (19 roots) | 56 | ❌ K, pose, hands (generated video) | K from the source robot clip's camera if the generator kept the framing (check), else learned calibration; ViDiHand2 |

## Not egocentric human (stay in the robot pipeline)

groot-x-embodiment-sim (sim G1), humanoid-everyday g1/h1 (teleop; h1 has r4r), vitra-teledata
(teleop; geometry twin calibrated).

## Scope now (user, 2026-12-01)

Only data that is available or easy to get: no SLAM, no ViDiHand2, no learned-calibration passes for
now. Missing head poses and hands stay NaN (listed above) until those passes are decided.

## Common tools to build

1. Lens fitting (double sphere, radtan, Aria) → spec form + residual.
2. K from 3D hands vs 2D detections (needs a 2D hand detector).
3. Learned single-image calibration for clips with nothing (cross-checked against (2) where hands exist).
4. SLAM / VO for head pose where none exists (GPU, HF jobs; metric with known K + depth or stereo).
5. Upstream extraction jobs (MCAP, pickles, calibration files) on HF CPU jobs.
6. ViDiHand2 for missing hands (later pass).
