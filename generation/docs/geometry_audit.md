# Geometry audit with the released log-depth codec

Use `script/validate_geometry_logdepth_v2.py` for geometry checks on the
released `*_depth.mkv` files. The legacy `validate_geometry_snapshot.py`
report treated uint16 log codes as linear depth units, so its depth residuals,
reprojection errors, and oracle-warp metrics are superseded by a v2 rerun.
Its intrinsics and pose/baseline checks are independent of depth decoding and
remain valid.

## Fixed audit sample

`script/geometry_audit_samples/geometry_validation_sample_20260506.json`
contains the 50 relative scene paths of the original audit, plus its fixed
frames (20 and 40), camera pairs (0→1 and 0→5), seed, and audit resolution.
The JSON records the SHA-256 of the source report the paths were taken from.

From the `generation/` directory, run a two-scene smoke test:

```text
python script/validate_geometry_logdepth_v2.py \
  --dataset-root /path/to/Stereo_dataset \
  --report-dir /path/to/smoke-report \
  --smoke-test-scenes 2
```

Run the complete 50-scene sample:

```text
python script/validate_geometry_logdepth_v2.py \
  --dataset-root /path/to/Stereo_dataset \
  --report-dir /path/to/full-report
```

Both commands audit frames 20 and 40. The full command covers the 50-scene
sample.

## Decoding path

The v2 path performs these operations in order:

1. FFmpeg selects frames by zero-based decoded-frame ordinal and emits the
   lossless `gray16le` codes.
2. `stereogenbench_io.depth.decode_depth_codes` converts those codes with the
   public logarithmic formula.
3. The geometry routines receive decoded metres. A compatibility adapter
   returns a scale of 1.0 because the reused projection code converts metres
   to centimetres to match the stored pose translations.

The report distinguishes three boundary cases:

- `q=0` is invalid and decodes to NaN.
- `q=1` decodes to 0.1 m. It may mean an exact 0.1 m source value or a value
  clipped at the lower codec bound; those cases cannot be distinguished after
  encoding, so the report counts `q=1` separately.
- `q=65535` decodes to 5000 m and is canonically valid, but may be upper-bound
  saturation. The default geometry policy excludes these pixels from
  residual/warp calculations while retaining their count and ratio.
  `--saturated-policy include` is meant for a labeled sensitivity run.

## What the report checks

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
distortion. Reprojection and oracle-warp values depend on nearest-neighbour
depth resizing at 320×320 and on a particular occlusion threshold and z-buffer
implementation, so read them as audit diagnostics.
