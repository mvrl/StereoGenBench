# EXP-RES-METHOD-01 Stage B execution chain

This directory contains the isolated method-input-resolution experiment. It
does not reuse or overwrite the frozen Pair predictions.

Frozen design:

- four cells: GenStereo official 768, GenStereo common 512, ZeroStereo
  official 1280, and ZeroStereo common 512;
- three base seeds: 42, 314159, and 271828;
- per-sample seed: the first 31 bits, big-endian, of
  `SHA256(UTF8(experiment_id|base_seed|sample_id))`;
- 833 rows and 281 scenes, with four shards per seeded cell;
- one-row smoke for all 12 method/variant/base-seed combinations;
- common 832x480 PSNR/SSIM scorer;
- both GPU arrays are capped at two concurrent one-GPU tasks.

The proposed resolution contract must be frozen before any inference and
copied to `resolution_method_plan.frozen.json` before `prepare_cpu.sbatch`
runs. The user specified the research question; the practical-equivalence
margins are implementation choices frozen before results. The prepare job
binds the source 833-row Pair
decision, frozen contract, manifest, prepared inputs, geometry/path-map
artifacts, and all three new runner sources by SHA-256. Its output reports the
execution-plan SHA-256.

Frozen implementation-contract SHA-256:
`094f84a6c07463c0dd6d6eb54d739102c3d9c516d91fd90787ff47d083cc90e1`.

Submission order:

1. Submit `prepare_cpu.sbatch` with a new run root, the frozen Pair
   main-decision hash, and the frozen resolution-config hash.
2. After it completes, submit `smoke_array.sbatch`, exporting that run root and
   the reported execution-plan hash.
3. Submit `full_array.sbatch` with an `afterok` dependency on the entire smoke
   array. Do not release the full panel when any smoke cell fails.
4. Submit `postprocess_cpu.sbatch` with an `afterok` dependency on the entire
   full array, exporting the full array job ID and the same frozen hashes.

The postprocess job hash-verifies and hardlinks all 9,996 predictions into 12
canonical seeded cells and scores every cell. It produces an auxiliary
per-sample seed-average analysis plus the formal seed-aware decision. The
formal validator first aggregates paired effects within each base-seed/scene
cell, then performs a paired two-way bootstrap across base seeds and scenes for
per-method score equivalence and cross-method ranking-gap stability. Its
terminal artifact is
`06_analysis/RESOLUTION_METHOD_COMPLETION.json`. `technical_completion=PASS`
means the full ledger is complete; the separate `scientific_claim` fields state
whether the equivalence claim is supported by the frozen margins.

At `%2`, this chain itself uses at most two GPUs. Based on the completed Pair
shard timings, the 48-task full array is expected to need roughly 8–14 hours of
GPU execution after allocation, plus smoke, queue, and CPU postprocessing. It
therefore remains a full 833-row experiment under the 48-hour rule. When other
experiment chains are active, their combined running GPU count must still stay
at or below four.
