# Geometry audit with the released log-depth codec

Use `script/validate_geometry_logdepth_v2.py` for geometry checks on the
released `*_depth.mkv` files. Do not use the depth-dependent numbers from the
legacy `validate_geometry_snapshot.py` report: that path treated uint16 log
codes as linear depth units. Its intrinsics and pose/baseline checks do not
depend on depth decoding, but its depth residuals, reprojection errors, and
oracle-warp metrics must be replaced by a v2 rerun.

## Fixed audit sample

`script/geometry_audit_samples/geometry_validation_sample_20260506.json`
contains the exact 50 relative scene paths recovered from the original audit,
plus its fixed frames (20 and 40), camera pairs (0→1 and 0→5), seed, and audit
resolution. The JSON records the SHA-256 of the source report from which the
paths were recovered.

Run a two-scene smoke test:

```text
python script/validate_geometry_logdepth_v2.py \
  --dataset-root /path/to/Stereo_dataset \
  --report-dir /path/to/smoke-report \
  --smoke-test-scenes 2
```

Run the complete recovered 50-scene sample:

```text
python script/validate_geometry_logdepth_v2.py \
  --dataset-root /path/to/Stereo_dataset \
  --report-dir /path/to/full-report
```

Both commands audit only frames 20 and 40. The full command is a 50-scene
sample audit, not an all-scene or all-frame validation.

## Decoder boundary

The v2 path performs these operations in order:

1. FFmpeg selects frames by zero-based decoded-frame ordinal and emits the
   lossless `gray16le` codes.
2. `stereogenbench_io.depth.decode_depth_codes` converts those codes with the
   public logarithmic formula.
3. The geometry routines receive decoded metres. A documented compatibility
   adapter returns a scale of 1.0 only because the reused projection code
   converts metres to centimetres to match the stored pose translations.

No uint16 code is multiplied by a linear `0.1` scale in the v2 path.

The report distinguishes three boundary cases:

- `q=0` is invalid and decodes to NaN.
- `q=1` decodes to 0.1 m. It may mean an exact 0.1 m source value or a value
  clipped at the lower codec bound; those cases cannot be distinguished after
  encoding, so the report counts `q=1` separately.
- `q=65535` decodes to 5000 m and is canonically valid, but may be upper-bound
  saturation. The default geometry policy excludes these pixels from
  residual/warp calculations while retaining their count and ratio. Use
  `--saturated-policy include` only for an explicitly labeled sensitivity run.

## What the report does and does not establish

The intrinsics check recomputes `fx` and `fy` from the stored focal length,
sensor dimensions, and decoded image dimensions. The pose/baseline check
compares Euclidean camera-center distances with the stored pair baselines.
The cross-view checks retain both optical-axis and ray-range sensitivity
calculations and run a reduced-resolution forward-warp diagnostic. The
canonical interpretation is optical-axis depth: the Unreal Engine 5.5
`MovieRenderQueue_WorldDepth` material stores `SceneDepth` in
`FinalImageZDepth.R`, while G is the derived camera-center ray range
`R / -dot(CameraDirectionVector, CameraVectorWS)`.

The projection calculation assumes Unreal local axes `+X` forward, `+Y`
right, `+Z` up, camera-to-world quaternions, centered principal point, and no
distortion. Reprojection and oracle-warp values use nearest-neighbour depth
resizing at 320×320 plus a particular occlusion threshold and z-buffer
implementation; they are audit diagnostics, not model benchmark scores.
