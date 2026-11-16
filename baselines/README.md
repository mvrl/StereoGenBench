# Baseline adapters

The adapters cover GenStereo, ZeroStereo, StereoDiffusion,
Stereo-from-Mono, Mono2Stereo, SVG, StereoCrafter, StereoCrafter-Zero,
StereoSpace, StereoPilot, ImmersePro, and 3D Photography.

`uniform/<method>/` retains the original adapter names. Each inference adapter
accepts a manifest; `IPD_gaussian/` and `unseen/` prepare the corresponding
historical benchmark layouts. `evaluation/` contains calibration controls and
captured-video experiments. The current general evaluator is in `../evaluation/`.

## Paths and environments

Defaults are relative to this checkout, or to `STEREOGENBENCH_WORKSPACE`:

```text
third_party/<method>/       upstream model checkouts
checkpoints/<method>/       model assets
data/                      dataset trees
runs/baselines/             manifests, predictions and work directories
```

Use each adapter's `--manifest`, `--repo`, `--output-root`, and other supported
path flags to select your files. A model with a separate subprocess environment
also needs its `--python` option set to that environment's Python executable.
Configuration files referenced by StereoPilot/StereoSpace must be supplied from
their upstream repositories and adapted to your checkpoints.

For example, in a configured StereoDiffusion environment:

```bash
python baselines/uniform/StereoDiffusion/scripts/run_stereodiffusion_oracle_uniform.py \
  --manifest /path/to/video_manifest.csv \
  --repo /path/to/StereoDiffusion \
  --depthmodel-path /path/to/dpt_hybrid.pt \
  --output-root runs/stereodiffusion --work-root runs/stereodiffusion-work \
  --status-jsonl runs/stereodiffusion-status.jsonl
```

Each adapter keeps its method's historical preprocessing and model interface,
so input assumptions differ between G0 geometry, monocular estimates, and G1
camera conditioning. Use the [rebuttal workflow](../experiments/rebuttal/README.md)
for controlled frame-level comparisons.
