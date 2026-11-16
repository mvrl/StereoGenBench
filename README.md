# StereoGenBench

Tools for generating the six-camera StereoGenBench dataset, evaluating stereo
generation methods, and running the paired-baseline, resolution, geometry, and
transfer experiments.

## Layout

| Directory | Contents |
| --- | --- |
| `generation/` | Unreal Engine production pipeline and `stereogenbench_io` RGB/depth/pose loader |
| `evaluation/` | Current-release manifests, frame/video metrics, and summaries |
| `baselines/` | Inference adapters and benchmark input preparation |
| `experiments/rebuttal/` | Paired-baseline, resolution, and G0/G1 analyses |
| `experiments/transfer/` | M2SVid training overlay and sim-to-real preparation |
| `cluster/legacy/` | Slurm templates from the original runs |
| `docs/` | Protocol, source inventory, and testing notes |

## Install

Use Python 3.10 or newer. Install the loader and CPU test dependencies:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

For learned evaluation metrics, install `evaluation/requirements.txt` in the
environment containing the relevant model assets. Each baseline method and
M2SVid runs in its own upstream environment.

## Quick start

```bash
python tools/sgb.py --list
python tools/sgb.py manifest --dataset-root /path/to/Stereo_dataset \
  --output runs/current_pairs.csv
python tools/sgb.py evaluate \
  --manifest evaluation/manifests/current_release_primary_pairs.csv \
  --dataset-root /path/to/Stereo_dataset \
  --pred-root /path/to/predictions --model-name MODEL --variant VARIANT \
  --output-root runs/evaluation --metrics psnr ssim
```

Video predictions use `<pred-root>/<sample_view_id>/generated_<target_view>.mp4`.
Rebuttal frame predictions use `<prediction-root>/<sample_id>.png` with their
own manifest schema.

The bundled 739-scene manifest describes the current dataset release. The
paper and rebuttal runs used their own frozen manifests and prediction assets,
and reproducing those numbers requires both.

## Workflows

- [Generate data and load scenes](generation/README.md)
- [Evaluate predictions](evaluation/README.md)
- [Run baseline adapters](baselines/README.md)
- [Run rebuttal analyses](experiments/rebuttal/README.md)
- [Prepare M2SVid transfer experiments](experiments/transfer/README.md)
- [Sources and licenses](docs/SOURCES.md)
- [Testing](docs/VALIDATION.md)

Dataset media, pretrained weights, generated predictions, Unreal/Fab assets,
and local environments are supplied separately. Authored code is MIT licensed;
the M2SVid overlay retains its Apache 2.0 license. See [dataset terms](DATASET_LICENSE.md).
