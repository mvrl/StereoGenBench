# ReCamMaster G1 exact FID/FVD rerun

These scripts rerun the frozen StereoGenBench paper-metric FID/FVD evaluator
on the existing ReCamMaster predictions.

Two target protocols are kept separate:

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
- every prediction, target, frame, and clip must be present.

Existing July 29/30 FID/FVD outputs are kept as historical diagnostics.

The frozen paper scripts have SHA-256 values
`f50b37ac9112faf4157a79bd7c5816f99a36bc93fb2a76b59ae476caef10d86f`
for FID and
`0f5ddde736ac120cb3ea7a3740b71822a04a7c9ffbe58cead9b4817fc5691410`
for FVD. The release copies differ from them only in configurable default path
constants.

The current G1 panel contains 281 Uniform and 265 IPD-Gaussian samples; the
submitted Table 5 snapshot contained 286 and 268. Report these results as the
paper metric implementation on the current FOV-matched panel.

Both `bench_pred` and `bench_ref` were decoded from the inference triptych and
encoded as H.264 quality 8. This symmetric processing adds a second lossy
encode and is part of the reported protocol.

## Completed result

The frozen evaluator rerun completed on 2026-07-30:

| Target protocol | Branch | n | Frames | I3D clips | FID | FVD |
|---|---|---:|---:|---:|---:|---:|
| `fov_matched` | Uniform | 281 | 22,761 | 4,777 | 8.6183 | 30.5160 |
| `fov_matched` | IPD Gaussian | 265 | 21,465 | 4,505 | 6.3515 | 14.2397 |
| `table5_raw` (diagnostic only) | Uniform | 281 | 22,761 | 4,777 | 71.8739 | 396.6907 |
| `table5_raw` (diagnostic only) | IPD Gaussian | 265 | 21,465 | 4,505 | 52.6078 | 416.4043 |

Both target protocols passed a fresh Uniform limit-9 identity canary with
FID=0 and FVD=0. Full validation requires exact expected counts, explicit
`missing=[]`, `real_cache_hit=false`, fixed metric parameters, matching
manifest hashes, and the frozen evaluator/weight hashes. The `fov_matched`
rows are the reportable current-panel results.
