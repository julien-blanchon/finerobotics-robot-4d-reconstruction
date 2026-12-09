"""SOMA-X hands fitted to unified 3D hand joints (docs/ego-spec.md, "SOMA-X hands").

Small and standalone (torch + numpy; no Warp, USD or SOMA-X at runtime):

- `model`: the SOMA-X hand skeleton from `somax_hand.npz` (constants extracted by `build` from
  SOMA-X's native Apache-2.0 hand assets), FK, pose prior, conversion to `SOMAHandLayer` inputs.
- `fit`: shape per sequence, batched pose (analytic start + Levenberg-Marquardt), joint-definition
  offsets per source.
- `hands`: episodes in, the `somax.*` columns out (`fit_episodes`), QA flags.
- `calibrate`: per-source offsets and accuracy on the sample outputs (`calibration.json`).
- `export`: the second pass over an exported root (`jupiter/hf/ego_somax.py`).
- `viewer_asset`: the mesh/skin/rig bundle for an in-browser LBS, and its reference LBS.
"""
