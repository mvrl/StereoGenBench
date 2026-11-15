# M2SVid transfer experiments

`m2svid_overlay/` contains the StereoGenBench additions and modified files for
Google Research M2SVid commit `11b0133093d6abfcc6ff953890edf05457975318`.
The complete recovered source tree is preserved separately in the local source
snapshot; this repository carries the smaller overlay and its Apache 2.0 license.

## Set up

```bash
git clone --recursive https://github.com/google-research/m2svid.git third_party/M2SVid
git -C third_party/M2SVid checkout 11b0133093d6abfcc6ff953890edf05457975318
git -C third_party/M2SVid submodule update --init --recursive
cp -R experiments/transfer/m2svid_overlay/. third_party/M2SVid/
```

Install M2SVid's upstream environment and obtain its required model assets.
The overlay changes `m2svid/data/utils.py`, `make_m2svid_init.py`, adds the
StereoGenBench preparer, and supplies training/testing configurations.

From the M2SVid checkout, prepare the four-video training layout:

```bash
python data_preprocess/stereogenbench_prepare.py build \
  --src_root /path/to/Stereo_dataset/train \
  --out_root data/stereogenbench/full_allpairs --pair_mode all
```

Check `--help` for the supported pair modes before selecting a run. Training
YAMLs use checkout-relative `data/stereogenbench/` paths. Adjust them to your
dataset, and use the upstream training entrypoint with the selected config.
Historical scheduling recipes are in `../../cluster/legacy/experiments/transfer/`.

## Sim-to-real preparation

`preparation/sim2real_disparity.py` selects real stereo clips and estimates
pseudo-disparity with FoundationStereo. Set `FOUNDATION_STEREO_ROOT` to its
checkout and pass the checkpoint through `--ckpt`.

`preparation/prepare_m2svid_eval.py` builds left/right/reprojected/mask videos.
Set `M2SVID_ROOT` to the configured M2SVid checkout, then:

```bash
python experiments/transfer/preparation/prepare_m2svid_eval.py \
  --phase1 /path/to/selected-real-clips --out /path/to/eval-quads
```

This repository contains preparation and configuration code. It does not
bundle the final transfer checkpoint or claim to reproduce the reported
6.07-epoch results. Original source hashes and checkpoints must remain paired
with their historical experiment records; the cleaned source has new hashes.
