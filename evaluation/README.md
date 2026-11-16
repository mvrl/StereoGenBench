# Evaluation

Release: `v20260727_01`.

This directory contains the StereoGenBench evaluator, CPU reference
definitions of its metrics, tests, and the manifest for the current public
dataset release.

Related resources:

- [Generation and loading tools](../generation/README.md)
- Dataset: https://huggingface.co/datasets/stereo-dataset/stereo-dataset

## Manifest

`evaluation/manifests/current_release_primary_pairs.csv` describes the current
739-scene release tree:

- 265 seen-IPD scenes
- 281 seen-Uniform scenes
- 91 unseen-IPD scenes
- 102 unseen-Uniform scenes

The submitted result tables used a separate manifest. Reproducing those
numbers requires that manifest together with the per-method predictions,
wrappers, checkpoints, and feature caches of the original runs. Use the
current manifest for new evaluations of the current release.

## Contents

- `evaluation/manifests/build_primary_pair_manifest.py` builds sorted
  `cam_00` to `cam_01` rows with paths relative to `DATASET_ROOT`.
- `evaluation/manifests/current_release_primary_pairs.csv` is the generated
  739-row current-release manifest.
- `evaluation/manifests/current_release_primary_pairs.summary.json` records
  counts, schema version, and the manifest SHA-256.
- `evaluation/metrics/evaluate_stereogenbench_metrics.py` computes per-sample
  PSNR, SSIM, LPIPS, EMatch, P-PSNR, SD-GT, and SD-FS.
- `evaluation/metrics/metric_contracts.py` provides CPU-only reference
  definitions, JSON-safe perfect-PSNR aggregation, empty-set semantics, and
  dataset-root path containment checks.
- `evaluation/metrics/compute_fid_metrics.py` and
  `compute_fvd_metrics.py` compute grouped distributional metrics.
- The remaining metric scripts summarize and filter outputs.
- `evaluation/tests/test_evaluation_contracts.py` checks the reference
  definitions without model checkpoints.

## Install and test

Python 3.10 or newer is recommended.

```bash
python -m pip install -r evaluation/requirements.txt
python -m unittest discover -s evaluation/tests -v
```

The reference-definition checks need only NumPy. The end-to-end PSNR/SSIM
checks also use OpenCV and the evaluator's runtime imports from
`evaluation/requirements.txt`. Learned metrics need the external model assets
listed below.

## Build the current-release manifest

```bash
python evaluation/manifests/build_primary_pair_manifest.py \
  --dataset-root /path/to/Stereo_dataset \
  --output evaluation/manifests/current_release_primary_pairs.csv
```

The builder checks the expected current-release counts by default. Media paths
in the CSV are relative and must be resolved with `--dataset-root` or
`STEREOGENBENCH_DATASET_ROOT`.

## Run PSNR and SSIM

```bash
python evaluation/metrics/evaluate_stereogenbench_metrics.py \
  --manifest evaluation/manifests/current_release_primary_pairs.csv \
  --dataset-root /path/to/Stereo_dataset \
  --pred-root /path/to/predictions \
  --model-name MODEL \
  --variant VARIANT \
  --output-root /path/to/evaluation_outputs \
  --metrics psnr ssim
```

Outputs are tagged with metric contract `stereogenbench-eval-v2.1` and written
as strict JSON (`allow_nan=False`). A perfect frame has infinite PSNR, so an
aggregate that includes one is infinite: numeric `psnr` is `null`,
`psnr_is_infinite` is `true`, and the finite/infinite/valid frame counts are
reported alongside. `--skip-existing` recognizes this representation.

Result JSON/CSV/status files record paths as `DATASET_ROOT/...` and
`PRED_ROOT/...` and omit hostnames, CUDA environment values, and absolute
local paths. Pass `--include-machine-provenance` to record those details; the
grouped FID/FVD scripts and the metric summarizers accept the same flag.

`gt_disparity_npz` is empty in the current manifest because the dataset
distributes metric depth. `sd_gt` therefore needs a separate depth-to-disparity
preparation step; the other metrics ignore that field.

## Metric notes

- PSNR, SSIM, and LPIPS measure agreement with the target image. For
  calibrated or monocular methods they also reflect geometry, alignment, and
  the method's camera assumptions, so compare them within a tier.
- EMatch defaults to the submitted containment contract:
  `100 * (1 - |M_gt intersection M_pred| / min(|M_gt|, |M_pred|))`.
  Both match sets empty is undefined; exactly one empty set scores 100.
- SD-GT is the `legacy-v1` implementation, without occlusion filtering, robust
  outlier rejection, or a valid-pixel ratio.
- Metrics are computed on a common 832 x 480 grid by default. Each method
  keeps its own input resolution and crop/pad preprocessing.

Learned metrics need external assets, obtained separately: DeDoDe weights for
EMatch, the FoundationStereo repository, checkpoint, and config for the SD
metrics, and a TorchScript I3D model for FVD.

## Licensing

Authored source code is MIT licensed; see `../LICENSE`. The rendered dataset
and its metadata are covered by `../DATASET_LICENSE.md` and distributed
separately.
