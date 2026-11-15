# StereoGenBench Generation and Loading Artifact

Release: `v20260727_01`.

This anonymous artifact contains the Unreal Engine production pipeline used to
generate the released six-camera stereo-video dataset, together with a tested
Python loader for RGB, metric depth, and camera poses.

Related resources:

- Dataset: https://huggingface.co/datasets/stereo-dataset/stereo-dataset
- Companion basic-evaluation artifact:
  [anonymous basic-evaluation endpoint](https://anonymous.4open.science/r/submission-artifact-evaluation-2026a-50B9/README.md)

## Scope boundary

This endpoint supports inspection of the generation configuration, local
reconstruction of the Unreal project after separately obtaining the listed
third-party assets, exact decoding of the released depth representation, and
geometry audits on released scenes. It does not bundle dataset media,
third-party Unreal/FBX assets, model predictions, checkpoints, metric caches,
or the unrecovered manifest and wrappers used for the submitted result tables.
The companion endpoint provides the independently packaged basic evaluator and
current-release manifest; neither endpoint alone claims exact reproduction of
the submitted tables.

## Dataset snapshot

- Unreal Engine: `5.5.x` (the original runs used `5.5.4`)
- Camera rig: `6` synchronized cameras (`15` unordered view pairs)
- Video format: `1280 x 1280`, `81` frames, `15 fps`
- Public snapshot: `8,493` complete scenes across `25` maps
- Train split: `7,754` scenes
- Eval split: `739` scenes
- Baseline families:
  - `IPD_Gaussian`
  - `Uniform`
  - `Pairwise_Uniform`

| Split | IPD_Gaussian | Uniform | Pairwise_Uniform | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 3,289 | 774 | 3,691 | 7,754 |
| Eval | 356 | 383 | --- | 739 |

## Production pipeline

The bundled production loop:

1. selects an environment map from the Unreal content library;
2. loads locally provided or already-imported characters and motion clips;
3. validates candidate poses;
4. selects grounded trusted spawns or safe walkable start points;
5. generates a camera trajectory around the subject;
6. builds the requested six-camera baseline family;
7. renders synchronized RGB and depth outputs with Movie Render Queue;
8. postprocesses per-camera outputs into compressed videos and metadata; and
9. finalizes `baseline.json`, `trajectory.json`, and scene-complete metadata.

The public dataset contains finalized per-scene videos and metadata rather than
raw Movie Render Queue frame folders.

## Load RGB, metric depth, and poses

The frame-index-aligned loader is under
[`stereogenbench_io/`](stereogenbench_io/). From the repository root:

```bash
python -m pip install .
python -m examples.load_scene /path/to/scene_000000 --camera 0 --frame 20
```

For an editable checkout with tests:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Depth MKVs are lossless FFV1 `gray16le` videos containing logarithmic uint16
codes. Code `0` is invalid. For `q > 0`, the exact decoding rule is

```text
depth_m = 0.1 * 50000 ** ((q - 1) / 65534)
```

Codes `1` and `65535` decode to the `0.1 m` floor and `5000 m` ceiling,
respectively. The loader exposes both boundary-code masks. A boundary code can
represent either an exact boundary value or clipping, so the code alone does
not prove clipping.

The stored scalar is `FinalImageZDepth.R`, the optical-axis/View-Z quantity
written as `SceneDepth` by Unreal Engine's world-depth material. It is not the
camera-center ray-range quantity stored in G.

RGB, depth, and camera pose must be matched by frame index rather than
container timestamp: RGB and depth files can advertise different frame rates
while containing the same 81 indexed frames. See
[`docs/depth_format.md`](docs/depth_format.md) for the complete contract and
the exact NPZ-to-FFV1 round-trip command.

## Geometry audit

`script/validate_geometry_logdepth_v2.py` performs the depth-aware audit with
the released logarithmic codec. The fixed recovered 50-scene sample is stored
at
`script/geometry_audit_samples/geometry_validation_sample_20260506.json`.
The audit's assumptions, two-scene smoke command, full-sample command, and
interpretation boundary are documented in
[`docs/geometry_audit.md`](docs/geometry_audit.md).

The older `script/validate_geometry_snapshot.py` remains useful for structure,
intrinsics, pose, and baseline checks, but its legacy depth-dependent
diagnostics treated log codes as linear values and are not authoritative.

## Reconstruct the Unreal project

1. Install Epic Games Launcher and Unreal Engine `5.5.x`.
2. Clone or download this repository.
3. Open `StereoDataset/StereoDataset.uproject` once in Unreal Editor.
4. Ensure these plugins are enabled:
   - `MovieRenderPipeline`
   - `MoviePipelineMaskRenderPass`
   - `PCG`
   - `Python Editor Script Plugin`
5. Download the required free Fab environment packs and install them under the
   `/Game/...` roots listed in [ASSET_MANIFEST.md](ASSET_MANIFEST.md).
6. Place locally licensed character FBX files under
   `external_assets/characters`.
7. Place locally licensed motion FBX files under `external_assets/actions`.
8. Allow Unreal to finish shader compilation and project indexing.

The current configuration expects 15 character FBX files and 30 animation FBX
files. Imported assets are placed under `/Game/DatasetImported/Characters` and
`/Game/DatasetImported/Animations`.

After the project opens, run the bundled Unreal Python entrypoint
`StereoDataset/Content/Python/run_production_batch.py` from the Unreal Python
console:

```python
import importlib
import run_production_batch

importlib.reload(run_production_batch)
run_production_batch.run_production_batch()
```

The corresponding configurable launcher is `script/run_production_batch.py`.
Common environment variables implemented by that launcher are:

- `STEREO_PROJECT_CONTENT_ROOT`
- `STEREO_OUTPUT_DIR`
- `STEREO_FALLBACK_OUTPUT_DIRS`
- `STEREO_PAIRWISE_UNIFORM_HISTOGRAM_PATH`

## Repository layout

- `script/ue_dataset_engine/`
  - scene generation, sequence construction, rendering, source import, and
    postprocess integration
- `script/run_production_batch.py`
  - configurable production launcher
- `script/run_render_process_delete_batch.py`
  - render/process/delete batch loop used by the production launcher
- `script/postprocess_*.py`
  - scene finalization and metadata assembly
- `script/convert_depth_archives_uint16_m.py`
  - depth archive conversion helper
- `script/camera_extrinsics.json` and `script/spawn_point_registry.json`
  - rig geometry and trusted-spawn metadata
- `stereogenbench_io/`
  - public RGB/depth/pose loader with frame-index alignment
- `tools/depth_npz_ffv1_roundtrip.py`
  - exact log-depth NPZ-to-FFV1 converter and round-trip validator
- `docs/depth_format.md` and `docs/geometry_audit.md`
  - release-format and audit contracts
- `StereoDataset/Content/Python/run_production_batch.py`
  - bundled Unreal Python console entrypoint
- `StereoDataset/StereoDataset.uproject`
  - Unreal project descriptor

## What is not included

This code-and-config artifact does not redistribute:

- rendered dataset media or local workspace snapshots;
- local logs, crash dumps, caches, or temporary reports;
- model predictions, checkpoints, per-sample metric outputs, or feature caches;
- proprietary or non-redistributable Unreal assets; or
- licensed FBX binaries.

## Licenses

Authored source code is released under the [MIT License](LICENSE). The rendered
dataset and authored dataset metadata use [CC BY 4.0](DATASET_LICENSE.md).
Neither license applies to the third-party source assets listed in
[ASSET_MANIFEST.md](ASSET_MANIFEST.md); those assets are not redistributed and
retain their original terms.
