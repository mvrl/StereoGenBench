# Source inventory

The repository combines the current generation/loading and evaluation releases
with source recovered from the research server on 2026-11-15.

| Component | Source |
| --- | --- |
| Generation and loader | Generation release commit `4ec73cebe318fb3cc7dbfa290cc0250413653faf` |
| Current evaluator | Evaluation release commit `828cc455909c7a15c6413fb084be8e419add9627` |
| Additional Unreal launchers | Server artifact commit `d2bb9bd4cd79327cb0a00c9480ac4c65e65ec0ea` |
| Baseline adapters and calibration | `benchmark_model_evaluation/image_models` working tree |
| Paired, resolution, G0/G1 experiments | `StereoGenBench_rebuttal_20260723/analysis/server_rebuttal` working tree |
| All-method resolution/protocol helpers | `EXP_RES_ALL11_20260728` and `EXP_RES_PROTOCOL_20260728` templates |
| Transfer | M2SVid commit `11b0133093d6abfcc6ff953890edf05457975318` plus working-tree modifications |
| Sim-to-real preparation | `genstereobench/sim2real_eval` and the FoundationStereo integration helper |

The private local recovery holds 1,104 selected source/configuration files,
42 additional scheduler sources, and the FoundationStereo helper. The first
two sets were verified file-by-file against server-generated SHA-256 manifests;
the helper was verified against a separate server SHA-256.

The original snapshots remain separate from this checkout. They retain
historical paths, recovery attempts, and source hashes for provenance. The
publication tree contains reusable workflows and selected scheduler templates;
superseded metric copies and machine-repair scripts remain in the snapshots.

## Licensing and external assets

- Authored generation, evaluation and experiment code uses the root MIT license.
- M2SVid-derived files retain their notices and
  [Apache 2.0 license](../experiments/transfer/M2SVID_LICENSE).
- Baseline models, FoundationStereo, DeDoDe, I3D and M2SVid dependencies are
  external installations governed by their upstream licenses.
- Dataset terms are in [DATASET_LICENSE.md](../DATASET_LICENSE.md).
- Unreal/Fab/Mixamo assets are described in
  [ASSET_MANIFEST.md](../generation/ASSET_MANIFEST.md) and are not bundled.

This checkout has not been pushed to an MVRL repository.
