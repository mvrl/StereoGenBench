# ReCamMaster G1 exact FID/FVD rerun

This package reruns the frozen StereoGenBench paper-metric FID/FVD evaluator
without changing the ReCamMaster predictions.

It keeps two target protocols separate:

- `table5_raw`: original StereoGenBench target videos, retained as a
  reference-mismatch diagnostic;
- `fov_matched`: the 832x480 target panels paired with the ReCamMaster
  predictions, used for the field-of-view-aligned paper-metric result.

The evaluator contract is:

- FID: released torchvision InceptionV3 `avgpool`/pool3 implementation,
  832x480 metric grid, every frame, stride 1;
- FVD: released TorchScript I3D implementation, 16-frame clips, sliding clip
  stride 4, 400-dimensional `log(probability)` representation;
- separate Uniform and IPD-Gaussian distributions;
- identity runs must be at most `1e-5`;
- no missing predictions, targets, frames, or clips are accepted.

Existing July 29/30 FID/FVD outputs are treated as historical diagnostics and
are not overwritten.

The frozen paper scripts have SHA256 values
`f50b37ac9112faf4157a79bd7c5816f99a36bc93fb2a76b59ae476caef10d86f`
for FID and
`0f5ddde736ac120cb3ea7a3740b71822a04a7c9ffbe58cead9b4817fc5691410`
for FVD. The release copies differ only in configurable default path constants,
not metric logic.

The current G1 panel contains 281 Uniform and 265 IPD-Gaussian samples, whereas
the submitted Table 5 snapshot contained 286 and 268. Results must therefore be
named as the paper metric implementation on the current FOV-matched panel, not
as an exact reproduction of the submitted panel.

Both `bench_pred` and `bench_ref` were decoded from the inference triptych and
encoded as H.264 quality 8. This processing is symmetric but introduces a
second lossy encode and must remain part of the reported protocol.

## Completed result

The frozen evaluator rerun completed successfully on 2026-07-30:

| Target protocol | Branch | n | Frames | I3D clips | FID | FVD |
|---|---|---:|---:|---:|---:|---:|
| `fov_matched` | Uniform | 281 | 22,761 | 4,777 | 8.6183 | 30.5160 |
| `fov_matched` | IPD Gaussian | 265 | 21,465 | 4,505 | 6.3515 | 14.2397 |
| `table5_raw` (diagnostic only) | Uniform | 281 | 22,761 | 4,777 | 71.8739 | 396.6907 |
| `table5_raw` (diagnostic only) | IPD Gaussian | 265 | 21,465 | 4,505 | 52.6078 | 416.4043 |

Both target protocols passed a fresh Uniform limit-9 identity canary with
FID=0 and FVD=0. Full validation requires exact expected counts, explicit
`missing=[]`, `real_cache_hit=false`, fixed metric parameters, matching
manifest hashes, and the frozen evaluator/weight hashes. Only the
`fov_matched` rows are reportable current-panel results.
