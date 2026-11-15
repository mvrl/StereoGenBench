# Rebuttal data contracts

## Inputs and scoring

Frame-level manifests identify `sample_id`, `pair_id`, `scene_label`,
`frame_index`, baseline, cameras, and exact source/target paths. Scoring expects
one PNG per sample and decodes the target by frame index. The default common
scoring grid is 832 x 480 with bicubic image resizing. Native model input
resolution is a separate experimental setting.

G0 inputs use decoded metric depth and calibrated rectified disparity:
`d_px = baseline_m * fx_px / depth_m`. Depth code 0 is invalid; for positive
uint16 code `q`, depth is `0.1 * 50000 ** ((q - 1) / 65534)` metres.
Disparity scales with horizontal resizing. Geometry validators retain checks
for rectification, sign, units, masks, and camera correspondence.

## Paired analysis

`merge_paired_metrics.py` matches both methods to the frozen manifest, checks
unique keys and prediction hashes, and accounts for successes and failures.
The default requires a complete panel. `--allow-incomplete` permits symmetric
missingness only and must be applied consistently to merger and analyzer.

Frames are averaged within pairs, then within scene/baseline bins. Bootstrap
intervals resample scenes. Cross-bin comparisons use shared scenes and paired
difference-in-differences estimates.

`validate_pair_decision.py` adds the predeclared decision rule: frozen config
hash, coverage thresholds, endpoint intervals, slope comparisons, and failure
ledgers. `render_pair_utility_figure.py` consumes the validated decision and
checks that it matches the metric CSV.

## Resolution and G1

Resolution scripts distinguish changes to model input resolution from changes
to scorer resolution. `resolution_seed.py` defines deterministic per-sample
seeds. `validate_resolution_decision.py` binds the statistical decision to its
predeclared config and paired data.

`g1_adherence/` tests StereoSpace camera conditioning. Its inputs and geometry
are separate from the G0 oracle-disparity interface. The
`g1_fid_fvd_exact_20260730/` scripts compare raw and field-of-view-matched
ReCamMaster targets using frozen paper metric implementations.

Historical source hashes in frozen experiment records refer to the original
recovered files. Cleanup changes source hashes; do not substitute cleaned code
when verifying a historical hash. Preserve new code/config/manifest hashes
for a new run.
