# StereoGenBench log-depth geometry audit v2

- Fixed sample: 50 scenes; frames [20, 40].
- Geometry pairs: [0, 1] and [0, 5].
- Decoder: `stereogenbench_io.depth.decode_depth_codes`; q=0 invalid, q>0 logarithmic metric depth.
- Saturated policy: `exclude`; q=65535 remains separately reported.

## Checks

- Intrinsics formula max deltas: fx 0 px, fy 0 px.
- Pose/baseline max absolute errors: adjacent 6.48014975013e-12 cm, pairwise 8.1286088971e-12 cm.
- Depth scan: 600 frames from 300 FFV1/gray16le streams; canonical valid ratio 1.00000000; saturated ratio 0.06655927.
- Selected depth convention: `optical_axis_depth_cm`.
- Aggregate convention medians (cm): {'optical_axis_depth_cm': 4.183512373856502e-06, 'ray_range_cm': 4.9719285179631925}.
- Reprojection: median 4.5450065e-08 px, p95 0.058535714 px.
- Reduced-resolution oracle warp: mean PSNR 29.5109 dB, mean global masked SSIM 0.95612.

## Scope limits

- This report covers only the listed scenes and selected frames; it is not an exhaustive dataset validation.
- Cross-view geometry is tested only for cam_00->cam_01 and cam_00->cam_05.
- Projection assumes Unreal local axes +X forward, +Y right, +Z up and treats stored quaternions as camera-to-world rotations.
- Intrinsics are derived from focal length, physical sensor size, and decoded image dimensions; no independently measured principal point or distortion model is available.
- Reprojection and oracle-warp metrics use nearest-neighbour depth resizing at 320x320, not native resolution.
- The depth-convention choice is an empirical comparison of cross-view residuals, not independent documentation of the renderer pass semantics.
- Oracle-warp PSNR and global masked SSIM are diagnostics of this specific z-buffer/threshold implementation, not benchmark model scores.
