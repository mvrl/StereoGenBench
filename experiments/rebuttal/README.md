# Rebuttal experiments

The recovered code covers paired-baseline comparisons, model/scorer resolution,
G0 geometry, G1 camera adherence, and field-of-view-matched distributional metrics.

## Main workflow

1. `prepare_paired_manifest.py`: build a frame-level manifest from scene/pair candidates.
2. `prepare_g0_frame_inputs.py`: decode RGB/depth and prepare calibrated G0 inputs.
3. `run_genstereo_g0.py` / `run_zerostereo_g0.py`: run the configured upstream model.
4. `score_frame_predictions.py`: score `<prediction-root>/<sample_id>.png`.
5. `merge_paired_metrics.py`: align both methods to the frozen manifest.
6. `analyze_paired_baseline.py`: compute scene-level summaries and bootstrap intervals.

Each script exposes its inputs through `--help`. The main steps are also
available through `python tools/sgb.py --list` from the repository root.

For example:

```bash
python tools/sgb.py score-frames \
  --manifest /path/to/paired_manifest.csv --dataset-root /path/to/Stereo_dataset \
  --prediction-root /path/to/predictions --method GenStereo --variant official_native \
  --metrics psnr ssim --score-width 832 --score-height 480 \
  --output-csv runs/metrics.csv --failure-csv runs/failures.csv \
  --summary-json runs/metrics.summary.json

python tools/sgb.py analyze-paired \
  --input-csv /path/to/merged_metrics.csv \
  --expected-manifest /path/to/paired_manifest.csv --metric psnr \
  --bootstrap-iterations 5000 --seed 20260724 \
  --output-json runs/paired_psnr.json --output-md runs/paired_psnr.md
```

Use the merger before the analyzer to retain complete success/failure accounting.
Use `--lower-is-better` when analyzing an error metric such as LPIPS.

## Additional experiments

| Code | Experiment |
| --- | --- |
| `g0_geometry.py`, `validate_g0_geometry.py` | Rectification, sign and disparity-unit checks |
| `run_*_resolution_g0.py`, `resolution_seed.py` | Native versus common model-input resolution |
| `score_resolution_scorer_grid.py`, `score_resolution_policy_matrix.py` | Scorer size and resize-policy sensitivity |
| `resolution_all11/` | All-11-method fixed-prediction scoring-grid sensitivity |
| `resolution_protocol/` | Frozen execution/runtime verification and stage finalization |
| `g1_adherence/` | StereoSpace camera-condition adherence |
| `g1_fid_fvd_exact_20260730/` | ReCamMaster raw/FOV-matched target evaluation |
| `validate_pair_decision.py`, `validate_resolution_decision.py` | Predeclared statistical decision rules |
| `render_pair_utility_figure.py` | Figure generation from validated paired results |

The scientific validation rules are documented in
[rebuttal_protocol.md](../../docs/rebuttal_protocol.md). They preserve sample
matching, units, failure accounting and statistical assumptions.

Cluster templates are in `../../cluster/legacy/`. Per-run manifests,
predictions, checkpoints and runtime records are external inputs. Historical
frozen source checksums refer to the original recovered snapshot, not this
refactored checkout.
