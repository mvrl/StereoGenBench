# All-method scoring-grid sensitivity

Re-score existing predictions for 11 methods at 416 x 240, 624 x 360 and
832 x 480. This changes the scorer grid, not model inference resolution.

`prepare_all11_inventory.py` selects the complete-case panel and builds tasks;
`run_all11_score_task.py` scores each CPU shard; `merge_all11_scores.py` produces
cell means, paired deltas and rank stability within compatible tier/media groups.
`finalize_all11_tranche.py` verifies the staged sources, inputs and outputs.

The historical design used 286 Uniform clips and a 204-clip IPD complete-case
intersection, producing 264 tasks and 16,170 metric rows. These are input
requirements of this experiment, not counts from a new run.

`all11_resolution_config.example.json` preserves the experiment settings with
placeholder paths. For a new run, set the paths, save a frozen config, and record
its hash before scoring. Historical execution hashes must be verified against
the original source snapshot.

Slurm files are in `../../../cluster/legacy/rebuttal/resolution_all11/`.
The finalizer expects a staged template directory containing its
`EXPECTED_TEMPLATE_FILES`, the selected config named
`all11_resolution_config.frozen.json`, and a `TEMPLATE_SHA256SUMS` manifest.
Use hashes of that actual staged directory; do not reuse historical hashes.
