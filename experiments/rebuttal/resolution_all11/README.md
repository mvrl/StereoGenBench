# All-method scoring-grid sensitivity

Re-score existing predictions for 11 methods at 416 x 240, 624 x 360 and
832 x 480. The predictions are fixed; only the scorer grid changes.

`prepare_all11_inventory.py` selects the complete-case panel and builds tasks;
`run_all11_score_task.py` scores each CPU shard; `merge_all11_scores.py` produces
cell means, paired deltas and rank stability within compatible tier/media groups.
`finalize_all11_tranche.py` verifies the staged sources, inputs and outputs.

The historical design used 286 Uniform clips and a 204-clip IPD complete-case
intersection, producing 264 tasks and 16,170 metric rows. The scripts expect
these counts as inputs.

`all11_resolution_config.example.json` preserves the experiment settings with
placeholder paths. For a new run, set the paths, save a frozen config, and record
its hash before scoring. Verify historical execution hashes against the
original snapshot.

Slurm files are in `../../../cluster/legacy/rebuttal/resolution_all11/`.
The finalizer expects a staged template directory containing its
`EXPECTED_TEMPLATE_FILES`, the selected config named
`all11_resolution_config.frozen.json`, and a `TEMPLATE_SHA256SUMS` manifest.
Compute the hashes from that staged directory.
