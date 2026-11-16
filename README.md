# StereoGenBench

Tools for generating the six-camera StereoGenBench dataset, evaluating stereo
generation methods, and running the paired-baseline, resolution, geometry, and
transfer experiments.

![Three released scenes, one per baseline regime, each shown as the first RGB frame and colour-coded depth of its six cameras](docs/figures/dataset_preview.jpg)

Each row is one scene of the
[released dataset](https://huggingface.co/datasets/stereo-dataset/stereo-dataset),
one per baseline regime: the first frame and the depth map (blue near, red
far) of its six synchronized cameras.

## Layout

| Directory | Contents |
| --- | --- |
| `generation/` | Unreal Engine production pipeline and `stereogenbench_io` RGB/depth/pose loader |
| `generation/plugin/` | Unreal plugin that runs the pipeline on your own maps, characters, and animations |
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

## Generate with your own assets

We are happy to provide a `generation/plugin/` packages the production pipeline as an Unreal Engine 5.5
plugin. Developers can use it to configure their own dataset production. You supply maps, characters, and animations, and one config file sets
the camera count, baseline distribution, focal range, resolution, clip length,
and the places where characters stand.

```toml
[project]
uproject = "D:/UnrealProjects/MyProject/MyProject.uproject"

[assets]
maps = ["/Game/Maps/Street"]
characters = ["/Game/Characters"]
animations = ["/Game/Animations"]

[cameras]
count = 4
baseline_mode = "uniform"
baseline_range_cm = [5, 30]
resolution = [1280, 720]

[run]
output_dir = "output"
scenes_per_map = 20

[spawn."/Game/Maps/Street"]
points_cm = [[0, 0, 0], [400, -200, 0]]
```

```bash
cd generation/plugin
python stereogen.py install --project D:/UnrealProjects/MyProject/MyProject.uproject
python stereogen.py doctor --config my_run.toml
python stereogen.py run --config my_run.toml
```

`install` copies the plugin into the project, `doctor` checks the config,
assets, and host tools, and `run` opens Unreal Editor, renders every camera,
and writes RGB video, metric-depth video, and camera poses per scene.

![Plugin output for two scenes: six cameras, each with an RGB frame and colour-coded depth](generation/plugin/figures/release_assets.jpg)

Two scenes rendered by the plugin with six cameras at 1280 x 1280. The
[plugin guide](generation/plugin/README.md) covers the config reference, spawn
points, output layout, and verified runs.

## Workflows

- [Generate data and load scenes](generation/README.md)
- [Generate with your own Unreal assets](generation/plugin/README.md)
- [Evaluate predictions](evaluation/README.md)
- [Run baseline adapters](baselines/README.md)
- [Run rebuttal analyses](experiments/rebuttal/README.md)
- [Prepare M2SVid transfer experiments](experiments/transfer/README.md)
- [Sources and licenses](docs/SOURCES.md)
- [Testing](docs/VALIDATION.md)

Dataset media, pretrained weights, generated predictions, Unreal/Fab assets,
and local environments are supplied separately. Authored code is MIT licensed;
the M2SVid overlay retains its Apache 2.0 license. See [dataset terms](DATASET_LICENSE.md).
