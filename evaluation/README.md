# StereoGenBench Basic Evaluation Artifact

Release: `v20260727_01`.

This anonymous artifact packages the basic StereoGenBench evaluator, explicit
metric contracts, tests, and a deterministic manifest for the current public
dataset release.

Related resources:

- Companion generation/loading artifact:
  [anonymous generation/loading endpoint](https://anonymous.4open.science/r/submission-artifact-2026a-4B74/README.md)
- Dataset: https://huggingface.co/datasets/stereo-dataset/stereo-dataset

## Provenance boundary

`evaluation/manifests/current_release_primary_pairs.csv` describes the current
739-scene release tree:

- 265 seen-IPD scenes;
- 281 seen-Uniform scenes;
- 91 unseen-IPD scenes; and
- 102 unseen-Uniform scenes.

This current-release manifest is **not** the unrecovered manifest used to
produce the submitted result tables. Exact reproduction of the submitted
numbers would additionally require that submitted manifest, per-method
predictions, wrappers, checkpoints, and feature caches. None of those assets
is claimed to be present here.

This clean release intentionally excludes legacy result snapshots, cluster
wrappers, and path-bearing provenance files. It provides explicit metric
contracts and a deterministic manifest for a fresh current-release rerun.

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
- The remaining metric scripts summarize and filter fresh outputs.
- `evaluation/tests/test_evaluation_contracts.py` checks the core contracts
  without requiring model checkpoints.

## Install and test

Python 3.10 or newer is recommended.

```bash
python -m pip install -r evaluation/requirements.txt
python -m unittest discover -s evaluation/tests -v
```

The pure contract checks require only NumPy. The included end-to-end
PSNR/SSIM integration checks additionally use OpenCV and the evaluator's normal
runtime imports from `evaluation/requirements.txt`. Full learned metrics require
the external model assets described below.

## Build the current-release manifest

```bash
python evaluation/manifests/build_primary_pair_manifest.py \
  --dataset-root /path/to/Stereo_dataset \
  --output evaluation/manifests/current_release_primary_pairs.csv
```

The builder validates expected current-release counts unless explicitly told
otherwise. Media paths in the CSV are relative and must be resolved with
`--dataset-root` or `STEREOGENBENCH_DATASET_ROOT`.

## Run dependency-light metrics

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

Outputs use metric contract `stereogenbench-eval-v2.1` and strict JSON
(`allow_nan=False`). A perfect frame has positive-infinite PSNR. If any
participating frame is perfect, the aggregate is mathematically infinite:
numeric `psnr` is `null`, `psnr_is_infinite` is `true`, and the explicit
finite/infinite/valid frame counts preserve the result. This representation is
recognized by `--skip-existing`.

By default, result JSON/CSV/status files contain privacy-safe
`DATASET_ROOT/...`, `PRED_ROOT/...`, and redacted references; they do not
contain hostnames, CUDA environment values, or absolute local paths. Use
`--include-machine-provenance` only when those machine details are deliberately
needed in a private audit. The same opt-in is available for the grouped FID/FVD
computers and metric summarizers. Review outputs before publishing regardless.

The current manifest intentionally leaves `gt_disparity_npz` empty because the
dataset distributes metric depth rather than prepared disparity files.
`sd_gt` therefore requires a separately documented depth-to-disparity
preparation step. Other metrics do not load that field.

## Metric-interpretation boundary

- PSNR, SSIM, and LPIPS are target-referenced image-agreement diagnostics.
  For calibrated or monocular methods they can combine synthesis quality,
  geometry, alignment, and the method's camera assumptions; they are not a
  pure perceptual-quality measure or a basis for cross-tier ranking.
- EMatch defaults to the submitted containment contract:
  `100 * (1 - |M_gt intersection M_pred| / min(|M_gt|, |M_pred|))`.
  Both match sets empty is undefined; exactly one empty set scores 100.
- The retained SD-GT implementation is explicitly `legacy-v1`. It does not
  implement occlusion filtering, robust outlier rejection, or a valid-pixel
  ratio and must be interpreted only under that contract.
- Metrics default to a common 832 x 480 output grid. This does not control the
  methods' native input resolution or crop/pad preprocessing.

Learned metrics require their external assets: DeDoDe weights for EMatch,
FoundationStereo repository/checkpoint/config for SD metrics, and a
TorchScript I3D model for FVD. These assets are not bundled.

## Licensing

Authored source code is MIT-licensed; see `LICENSE`. The referenced rendered
dataset and metadata are covered by `DATASET_LICENSE.md`; dataset media are not
included in this artifact.
