"""Self-calibration of egocentric cameras without vendor calibration (docs/ego-spec.md, "Reliable values").

Several independent estimators of one camera's lens, each validated against cameras with ground truth first:

- `sfm`: structure from motion with intrinsics shared over many inner frames of several clips (pycolmap);
- `rot`: frame-to-frame rotation angle of the image (essential matrix through a candidate focal) against
  the recorded camera pose's rotation angle;
- `vp`: orthogonal vanishing points of man-made scenes;
- `compare`: pixel error between two lenses over the delivered raster (at 512 px wide).

`hub` reads episode rows, per-frame columns and decoded frames through resolve + CDN byte ranges."""
