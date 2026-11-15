# Evaluation Manifest Schema

The evaluation scripts consume CSV manifests with one row per source/target
view pair. The released dataset provides the RGB videos, depth payloads, and
metadata; local manifests should point to those files after they are staged on
the evaluation machine.

`current_release_primary_pairs.csv` is generated deterministically from the
current release by `build_primary_pair_manifest.py`. Its media paths are
relative to `DATASET_ROOT` and are resolved by
`evaluate_stereogenbench_metrics.py --dataset-root ...` or the
`STEREOGENBENCH_DATASET_ROOT` environment variable. The adjacent
`current_release_primary_pairs.summary.json` records the row counts and SHA256.

This current-release manifest is **not** the exact submitted-result manifest.
The latter has not been recovered, and the packaged result snapshots contain
older group counts. Do not use this manifest to claim exact reproduction of
the submitted tables without rerunning the methods and metrics.

Required columns:

| Column | Meaning |
| --- | --- |
| `sample_view_id` | Stable row id, used as the prediction subdirectory name. |
| `sample_id` | Scene-level id without the source-view suffix. |
| `map_name` | Dataset map or benchmark branch identifier. |
| `scene_name` | Scene identifier inside the map. |
| `source_view` | Usually `left`; filtered by `--source-view`. |
| `target_view` | Usually `right`; prediction file is `generated_<target_view>.mp4`. |
| `source_rgb` | Path to the source-view RGB video. |
| `target_rgb` | Path to the target-view RGB video. |
| `gt_disparity_npz` | Optional prepared disparity payload used only by SD-GT. It is empty in the current-release manifest because the dataset distributes metric depth, not a precomputed disparity NPZ. |
| `frames` | Number of frames expected for the pair. |
| `width`, `height` | Original video resolution before metric resizing. |
| `fps` | Video frame rate. |
| `baseline_m` | Stereo baseline in meters. |
| `fx_px` | Horizontal focal length in pixels. |

Optional columns used by preparation or inference scripts include `scene_dir`,
`depth_mkv`, `depth_npz`, `depth_report_json`, `baseline_json`,
`preview_disp_png`, and `needs_hflip_for_genstereo`.

The prediction layout expected by all metric scripts is:

```text
<pred-root>/<sample_view_id>/generated_<target_view>.mp4
```

For example, if `sample_view_id` is `AssetsvilleTown__scene_003__left` and
`target_view` is `right`, the generated video should be:

```text
<pred-root>/AssetsvilleTown__scene_003__left/generated_right.mp4
```
